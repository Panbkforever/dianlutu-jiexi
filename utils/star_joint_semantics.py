"""固定 OCR 输入的结构解析：保留原文，只生成角色、单位和语义证据。

这些规则是可解释的初始评分，不是经过训练的概率。分类标签只作软证据，
尤其不能把 FastText 的“其它”当成无归属，也不做字形纠错或新增 OCR 框。
"""
from __future__ import annotations

from endpoint_categories import (ENDPOINT_CATEGORIES as SYMBOL_ENDPOINT_CATEGORIES)


from dataclasses import dataclass, field
import re
import unicodedata


PREFIX_TYPES = {
    "C": "capacitor", "R": "resistor", "L": "inductor",
    "D": "zener_diode", "ZD": "zener_diode", "LED": "zener_diode",
    "RV": "mov", "MOV": "mov", "F": "fuse", "FU": "fuse", "M": "motor",
    "P": "endpoint", "J": "endpoint", "U": "chip", "Q": "transistor",
}
FUNCTIONAL_SUFFIXES = {
    "C": {"IN", "OUT", "VLED", "TIME", "TIMING", "LOAD", "BYP", "BYPASS", "DEC", "REF", "EXT", "FILTER", "BULK", "HPF", "LPF"},
    "R": {"IN", "OUT", "LED", "PROG", "LOAD", "LIM", "IREF", "REF", "EXT", "SET", "SENSE", "PULLUP", "PULLDOWN", "FB", "BIAS", "P", "PU", "PD", "A", "B", "L", "IPROPI", "CHG", "ISET"},
    "L": {"IN", "OUT", "LOAD", "EXT"},
}
ROLE_NAMES = ("reference", "value", "attribute", "terminal_name")
GROUND_NAMES = {"GND", "VSS", "AGND", "DGND", "PGND", "GNDA", "GNDD", "AVSS", "DVSS"}
# IN/OUT 只接受端点后缀，不能把 INTERFACE、INFORMATION 等英文词当作信号。
ENDPOINT_RE = re.compile(r"^(?:(?:[AD]?VDD|[AD]?VCC|VSS|[APD]?GND|VLED|VIN|VOUT|GPIO|SCL|SDA|MOSI|MISO|CLK|INT|RESET|RX|TX|CS)[A-Z0-9_+./-]*|(?:IN|OUT|INPUT|OUTPUT)(?:[ABPN]|\d+|[_+./-][A-Z0-9_+./-]+)?)$")
CAPTION_FRAGMENTS = {"INTERFACE", "PROCESSOR", "HOST", "NOTES", "FIGURE"}
# 明确器件类型的词不能退化成其它图形的端点名；缺少目标时单列保存。
SPECIFIC_COMPONENT_NAMES = {"FUSE": "fuse", "MOV": "mov"}
# 完整位号优先于末尾单位：R3-A 必须先解析为位号，不能由尾部 A 推断电流。
REFERENCE_RE = re.compile(r"^(LED|MOV|ZD|RV|FU|[CRLDFMPJUQ])[-_]?\d+[A-Z]?(?:[-_][A-Z0-9]+)?$")
NUMBER = r"[-+]?\d+(?:\.\d+)?(?:E[-+]?\d+)?"
VALUE_RE = re.compile(rf"(?:^|[\s=:,/])({NUMBER})\s*([PNUMKGT]?)(OHM|R|F|H|HZ|V(?:AC|DC)?|A(?:AC|DC)?|W|°C|%)(?=$|[^A-Z0-9])")
NOTE_RE = re.compile(r"\b(?:TOP VIEW|BOTTOM VIEW|SIDE VIEW|THERMAL PAD|PAD[S]? NOT VISIBLE|NOT TO SCALE|TO HOST|PROCESSOR|NOTE[S]?|SEE FIGURE|FOR REFERENCE|TYPICAL APPLICATION)\b")


@dataclass
class TextFeatures:
    """一个原始文本记录的解析视图；置信分为规则支持强度，范围为 0～1。"""
    normalized: str
    roles: dict = field(default_factory=dict)
    reference: str = ""
    reference_type: str | None = None
    reference_strength: float = 0.0
    dimension: str | None = None
    value: str = ""
    terminal: str = ""
    note_strength: float = 0.0
    attributes: dict = field(default_factory=dict)
    # 子项只记录原文字符跨度，不新增OCR框；span为左闭右开的Python字符索引。
    text_parts: list = field(default_factory=list)

    def as_dict(self):
        return dict(normalized=self.normalized, roles=self.roles,
                    reference=self.reference, reference_type=self.reference_type,
                    reference_strength=self.reference_strength, dimension=self.dimension,
                    value=self.value, terminal=self.terminal,
                    note_strength=self.note_strength, attributes=self.attributes,
                    text_parts=self.text_parts)


def consumes_value_slot(features: TextFeatures | None, category: str | None, role: str) -> bool:
    """判断一条原始文本是否占用器件唯一的数值槽，返回布尔值。

    普通器件按文本内在数值而非所选角色计数，因此同值重复、位号+数值
    复合框及改选属性角色都不能绕过容量1。容差属于属性，端点/接地
    的电压等文本属于名称，不占普通器件数值槽；纯位号不因含数字计数。
    本函数不修改OCR、拆框或决定归属，未提供解析特征时按value角色约束。
    """
    if category in (SYMBOL_ENDPOINT_CATEGORIES | {'arrow', 'double_arrow', 'ground'}):
        return False
    if features is not None and features.dimension == 'tolerance':
        return False
    return bool(role == 'value' or features is not None and (
        features.value or any(p['role'] == 'value' for p in features.text_parts)))


def arrow_terminal_support(features: TextFeatures) -> float:
    """估计文本直接归属箭头的端点名称支持，返回 0～1 的规则分。

    输入为固定 OCR 的解析特征。位号、器件物理量及装配属性不给支持；
    短名称与 TO/FROM 指向短语可以得到支持，最终仍须参加对象/空归属竞争。
    该分数只用于 arrow，不改变其他对象的角色证据，也不判断导线关系。
    """
    token = features.normalized.strip()
    # OCR框含装饰性前导破折号时，只在名称解析视图去掉符号，保留输入原文。
    token = re.sub(r"^[—–]\s*", "", token)
    if not token or features.reference_type not in {None, "endpoint"}:
        return 0.0
    if features.attributes.get("functional_type") or token in {
            "NC", "N.C.", "DNP", "DNI", "OPTIONAL", "X5R", "X7R", "C0G", "NP0", "NPO",
            "C", "R", "L", "D", "M", "F", "RV", "MOV", "ZD", "FU"}:
        return 0.0
    if features.dimension not in {None, "voltage", "current", "ground"}:
        return 0.0
    if re.fullmatch(r"(?:TO|FROM|TOWARDS?)\s+[A-Z0-9][A-Z0-9 _+./()\-]{0,63}", token):
        return 0.95
    # 显式信号词组成的短语可跨空格/斜杠，避免四词规则将SPI说明误挡在候选外。
    # 只开放最长64字符且有SPI/I2C等信号词的名称，不开放一般长句标题。
    if (len(token) <= 64 and re.fullmatch(r"[A-Z0-9][A-Z0-9 _+./()\-]*", token)
            and re.search(r"\b(?:SPI|I2C|UART|GPIO|MOSI|MISO)\b", token)):
        return 0.90
    if features.note_strength >= 0.65:
        return 0.0
    if features.dimension in {"voltage", "current", "ground"}:
        return 0.90
    if features.terminal:
        return min(0.95, max(0.72, features.roles["terminal_name"]))
    # 数字开头的信号名也合法；纯数字仍不提供端点证据，物理量/位号已在前面排除。
    if (1 <= len(token.split()) <= 3 and re.fullmatch(r"[A-Z0-9][A-Z0-9 _+./()\-]{0,47}", token)
            and re.search(r"[A-Z]", token)):
        return 0.78
    return 0.0


def primary_value_key(features: TextFeatures) -> str:
    """把 R/C/L 的单一主参数换成 SI 数值键，供软冲突使用；不是文本纠错。

    等值写法（100nF 与 0.1uF、4R7 与 4.7OHM）共用一个键；容差、额定
    电压、范围及未确定的三位编码不产生主参数键。一个器件仍可有多条文本。
    """
    if 'primary_value_si' in features.attributes:
        return features.attributes['primary_value_si']
    if features.dimension not in {"capacitance", "resistance", "inductance"}:
        return ""
    value = features.value.strip()
    match = re.fullmatch(rf"({NUMBER})\s*([PNUMKGT]?)(?:OHM|R|F|H)?", value)
    embedded = re.fullmatch(r"(\d+)([RKM])(\d+)", value)
    if embedded:
        number = float(embedded[1] + '.' + embedded[3])
        prefix = embedded[2]
    elif match:
        number, prefix = float(match[1]), match[2]
    else:
        return ""
    factors = {"": 1, "R": 1, "P": 1e-12, "N": 1e-9, "U": 1e-6,
               "M": 1e6 if features.dimension == "resistance" else 1e-3,
               "K": 1e3, "G": 1e9, "T": 1e12}
    return format(number * factors[prefix], '.12g')


def parse_text_features(record: dict) -> TextFeatures:
    """按完整结构解析复合标注；不修改 record，也不更正 OCR 字符。"""
    raw = str(record.get("text", ""))
    normalized = unicodedata.normalize("NFKC", raw).strip().upper()
    normalized = normalized.replace("Μ", "U").replace("µ", "U").replace("Ω", "OHM")
    normalized = re.sub(r"\s+", " ", normalized)
    roles = dict(reference=0.10, value=0.16, attribute=0.20, terminal_name=0.10)
    features = TextFeatures(normalized, roles)
    # 括号属性与 /NC 保存在解析字段中；字符跨度对应解析视图，不伪造子框。
    attrs = re.findall(r"\(([^()]*)\)", normalized)
    if attrs:
        features.attributes["qualifiers"] = attrs
    body = re.sub(r"\([^()]*\)", "", normalized).strip()
    head = re.split(r"\s*=\s*", body, maxsplit=1)[0]
    compact = re.sub(r"\s+", "", head)
    # 同框位号只从首部完整词提取：C2,0.1uF/R1:1kΩ/R NOTE1均保留尾部结构。
    # 不把任意R/C开头单词视为位号，也不截断R3-A等完整标识。
    first = re.split(r"[\s,:]+", head, maxsplit=1)[0]
    embedded_reference = REFERENCE_RE.fullmatch(first)
    compound = bool(embedded_reference and first != compact)
    if compound:
        compact = first
    reference_match = REFERENCE_RE.fullmatch(compact)
    if reference_match:
        features.reference = compact
        features.reference_type = PREFIX_TYPES[reference_match.group(1)]
        features.reference_strength = 0.98
    else:
        for prefix, suffixes in FUNCTIONAL_SUFFIXES.items():
            suffix = compact[len(prefix):].lstrip("_-") if compact.startswith(prefix) else ""
            # 功能后缀可带序号，如 Rp1/Rp2；不把任意 R 开头英文都当电阻。
            if re.sub(r"\d+$", "", suffix) in suffixes:
                features.reference = compact
                features.reference_type = PREFIX_TYPES[prefix]
                features.reference_strength = 0.88
                break
        footnote = re.fullmatch(r"([CRL])\s*(NOTE\s*\d+)", head)
        if footnote:
            features.reference = footnote[1]
            features.reference_type = PREFIX_TYPES[footnote[1]]
            features.reference_strength = 0.90
            features.attributes['footnote'] = footnote[2]
        if compact in SPECIFIC_COMPONENT_NAMES:
            features.reference = compact
            features.reference_type = SPECIFIC_COMPONENT_NAMES[compact]
            features.reference_strength = 0.98
            features.attributes['specific_component_type'] = features.reference_type
        if not features.reference and compact in {"C", "R", "L", "D", "M", "F"}:
            features.reference = compact
            features.reference_type = PREFIX_TYPES[compact]
            features.reference_strength = 0.88
    if features.reference:
        roles["reference"] = features.reference_strength
        features.attributes["reference"] = features.reference

    # 等号右侧是数值视图；位号已命中时禁止将 R3-A 再解释为数值。
    value_body = body.split("=", 1)[1].strip() if "=" in body else body
    # 单位内空白属于同框解析视图，例如μ F；原OCR文本及框完全不变。
    if compound:
        value_body = head[len(first):].lstrip(' ,:')
    value_body = re.sub(r"\b([PNUM])\s+(F|H)\b", r"\1\2", value_body)
    value_body = re.sub(r"\s*(?:/\s*|\s+)(NC|DNP|DNI)\s*$", "", value_body)
    unit_match = VALUE_RE.search(value_body) if not features.reference or "=" in body or compound else None
    if unit_match:
        unit = unit_match.group(3)
        features.dimension = {"OHM": "resistance", "R": "resistance", "F": "capacitance", "H": "inductance",
                              "HZ": "frequency", "W": "power", "°C": "temperature", "%": "tolerance"}.get(unit, "voltage" if unit.startswith("V") else "current")
        features.value = unit_match.group(0).strip(" =:,/")
        roles["value"] = 0.98
    elif not features.reference or "=" in body or compound:
        short = re.fullmatch(rf"({NUMBER})\s*([KMG])(?:OHM)?(?:\s*/\s*NC)?", value_body)
        embedded = re.fullmatch(r"\d+[RKM]\d+(?:\s*/\s*NC)?", value_body)
        eia = re.fullmatch(r"\d{3}", value_body)
        if short or embedded:
            features.dimension = "resistance"
            features.value = value_body.split("/", 1)[0].strip()
            roles["value"] = 0.94
        elif eia:
            # 三位数字可能是电容/电阻编码；保留两种候选，不声称一定是电容。
            features.dimension = "component_code"
            features.value = value_body
            roles["value"] = 0.78
        elif re.fullmatch(NUMBER, value_body):
            features.value = value_body
            roles["value"] = 0.48
    if features.value:
        features.attributes["value"] = features.value
    assembly = re.search(r"(?:^|[\s/])(NC|DNP|DNI)\s*$", body)
    if assembly:
        features.attributes["assembly_condition"] = assembly[1]
    if attrs or assembly or features.attributes.get('footnote'):
        roles['attribute'] = max(roles['attribute'], .80)

    token = re.sub(r"\s+", "", body)
    if token in GROUND_NAMES:
        features.dimension = "ground"
        features.terminal = token
        roles["terminal_name"] = 0.98
    elif ENDPOINT_RE.fullmatch(token) or re.fullmatch(r"(?:VSS|GND)=(?:VSS|GND)", token):
        features.terminal = token
        roles["terminal_name"] = 0.95
    elif features.reference_type == "endpoint":
        features.terminal = features.reference
        roles["terminal_name"] = 0.90
    elif (not features.reference
          and re.fullmatch(r"[A-Z0-9][A-Z0-9_+./-]{0,15}", token)
          and re.search(r"[A-Z]", token)
          and token not in {"NC", "OPTIONAL", *CAPTION_FRAGMENTS}):
        # 开放端点名称候选只提供中等证据，还须有真实端点与合适几何支持。
        features.terminal = token
        # 未命中字典的多词名称证据略弱，仍允许 Input Supply、Flag 1 等靠局部
        # 图形支持归属；不能把普通短语去空格后当作高可信信号名强绑远处端点。
        roles["terminal_name"] = 0.68 if ' ' in body else 0.72
    if token in {"NTC", "PTC", "THERMISTOR", "TEMP"}:
        features.attributes["functional_type"] = "resistor"
        roles["attribute"] = 0.80
    elif token in {"DCM", "MOTOR", "BDC", "BLDC"}:
        features.attributes["functional_type"] = "motor"
        roles["attribute"] = 0.84
    elif token in {"SHORT", "SHORTED", "JUMPER"}:
        features.attributes["functional_type"] = "resistor"
        features.attributes["assembly_condition"] = token
        features.terminal = ""
        roles["terminal_name"] = 0.10
        roles["attribute"] = 0.92
    elif features.dimension == "tolerance":
        # 容差属于被动器件属性，不能被 OCR 的错误类别先验压成端点名。
        features.attributes["property_dimension"] = "tolerance"
        roles["attribute"] = 0.96
        roles["value"] = 0.20
    elif token in {"NC", "DNP", "DNI", "OPTIONAL"}:
        roles["attribute"] = 0.66
    elif re.fullmatch(r"[A-Z]+[A-Z0-9.+/-]*\d[A-Z0-9.+/-]*", token) and not features.reference and not features.value:
        roles["attribute"] = 0.52

    if token in CAPTION_FRAGMENTS or (NOTE_RE.search(normalized) and not features.attributes.get('footnote')):
        features.note_strength = 1.0
    elif len(normalized.split()) >= 4 and not features.value and not features.reference:
        features.note_strength = 0.65
    elif not normalized:
        features.note_strength = 1.0
    if features.note_strength:
        # 说明性证据降低归属角色支持但不删除候选；数值/位号结构仍可参与竞争。
        if not features.reference:
            roles["reference"] *= 1 - 0.8 * features.note_strength
        if not features.value:
            roles["value"] *= 1 - 0.8 * features.note_strength
        roles["terminal_name"] *= 1 - 0.9 * features.note_strength
    primary = primary_value_key(features)
    if primary:
        # 大写归一化不可抹去电阻显式 mΩ/mOhm 的毫欧含义；简称 1M 仍按兆欧。
        if features.dimension == 'resistance' and re.search(
                rf'{NUMBER}\s*m\s*(?:Ω|[oO][hH][mM]|[rR])(?:$|[^A-Za-z0-9])', raw):
            primary = format(float(primary) * 1e-9, '.12g')
        # 联合目标会反复查询主参数；解析一次后缓存，避免每个组选项重复跑单位正则。
        features.attributes['primary_value_si'] = primary
    features.text_parts = extract_text_parts(raw, features)
    return features


def extract_text_parts(raw: str, features: TextFeatures) -> list:
    """把同框标注分解为语义子项，并精确保留原文及字符跨度。

    只接受解析已确认的位号/参数/属性；结果用于对象确定后的角色集合，
    求解图仍按原OCR文本建立，避免拆框重复绑定和箭头容量失真。
    """
    parts = []
    def add(match, role, group=0):
        if match:
            start, end = match.span(group)
            parts.append(dict(text=raw[start:end], role=role, span=[start, end]))
    if features.reference:
        # 先匹配完整首词，再处理R NOTE1类的单字器件标识。
        ref = re.match(r"\s*([A-Za-z0-9_\-]+)", raw)
        if ref:
            value = ref[1].upper()
            if features.attributes.get('footnote'):
                start = ref.start(1)
                parts.append(dict(text=raw[start:start+1], role='reference', span=[start, start+1]))
            elif value == features.reference:
                add(ref, 'reference', 1)
    if features.value and features.dimension != 'tolerance':
        value = re.search(r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*(?:[pnuµμmkgt]?\s*(?:ohm|Ω|R|F|H|Hz|V(?:AC|DC)?|A(?:AC|DC)?|W|°C|%)|[kmg]|[rkm]\d+)(?![A-Za-z0-9])", raw, re.I)
        if value is None and re.fullmatch(NUMBER, features.value):
            # 无单位主值及三位编码也保留子项，不能因同时含括号属性而丢掉主值。
            value = re.search(rf"(?<![A-Za-z0-9]){NUMBER}(?![A-Za-z0-9])", raw, re.I)
        add(value, 'value')
    for m in re.finditer(r"(?<![A-Za-z0-9])(?:NC|DNP|DNI)(?![A-Za-z0-9])|\([^()]*\)|NOTE\s*\d+", raw, re.I):
        # 括号跨度只保留内容，去掉分隔符不虚构坐标。
        if m[0].startswith('('):
            start, end = m.start()+1, m.end()-1
            parts.append(dict(text=raw[start:end], role='attribute', span=[start, end]))
        else:
            add(m, 'attribute')
    return sorted(parts, key=lambda p: (p['span'][0], p['span'][1]))


def resolved_text_parts(record: dict, features: TextFeatures, category: str, selected_role: str):
    """对象确定后输出完整角色集合；不把备用角色当成同时成立的角色。

    Circle/T-shape沿用选中角色；arrow只返回一个端点名称子项。普通器件
    只有与器件类型相符的位号及已确认参数、属性进入输出，未拆解时保留整框。
    """
    raw = str(record.get('text', ''))
    if category in (SYMBOL_ENDPOINT_CATEGORIES | {'arrow', 'ground'}):
        role = 'terminal_name' if category == 'arrow' else selected_role
        return [role], [dict(text=raw, role=role, span=[0, len(raw)])]
    parts = [dict(p) for p in features.text_parts
             if p['role'] != 'reference' or features.reference_type == category]
    if not parts:
        parts = [dict(text=raw, role=selected_role, span=[0, len(raw)])]
    result_roles = [r for r in ROLE_NAMES if any(p['role'] == r for p in parts)]
    return result_roles, parts
