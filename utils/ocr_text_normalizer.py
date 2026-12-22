"""模块说明：ocr_text_normalizer相关处理逻辑。"""

import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# 处理OCR文本结果
OCR_CANDIDATE_LEXICON = {
    "resistance_units": (
        "R", "Ohm", "Ω", "kR", "kOhm", "kΩ", "MR", "MOhm", "MΩ",
    ),
    "capacitance_units": ("pF", "nF", "uF", "μF", "mF", "F"),
    "inductance_units": ("nH", "uH", "μH", "mH", "H"),
    "voltage_current_frequency_units": (
        "mV", "V", "uA", "μA", "mA", "A", "Hz", "kHz", "MHz",
    ),
    "reference_prefixes": ("R", "C", "L", "D", "U", "IC", "M", "RV"),
    "common_pin_names": (
        "GND", "VCC", "VDD", "VSS", "VIN", "VOUT", "EN", "RST", "CLK",
        "SDA", "SCL", "MOSI", "MISO", "TX", "RX", "NC", "GPIO",
    ),
}

_CANONICAL_OHM_UNIT = OCR_CANDIDATE_LEXICON["resistance_units"][1]


# 设置当前处理参数
# 设置当前处理参数
_Q_AS_OHM = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<value>\d+(?:\.\d+)?\s*(?:[kKmM])?)\s*[qQ]"
    r"(?![A-Za-z0-9_])"
)

# 设置当前处理参数
_ZERO_AS_O_IN_OHM = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<value>\d+(?:\.\d+)?\s*(?:[kKmM])?)\s*0[hH][mM]"
    r"(?![A-Za-z0-9_])"
)

_LEADING_VALUE_PUNCTUATION = re.compile(r"^[\s:;|]+(?=\d)")
_TRAILING_COMPONENT_NOISE = re.compile(r"^(?P<label>MOV|TVS|FUSE)\$$", re.IGNORECASE)
# 仅匹配整条数值加重复 p 的电容单位；允许小数、科学计数法及单位前空白。
# 调用位置位于芯片外部分支，不改动芯片名称或包含 ppf 的普通字符串。
_EXTERNAL_DUPLICATE_PF = re.compile(
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*ppf",
    re.IGNORECASE,
)
_COMMON_PIN_CANONICAL = {
    name.upper(): name.upper()
    for name in OCR_CANDIDATE_LEXICON["common_pin_names"]
}
_COMMON_PIN_CANONICAL.update({"PWDN": "PWDN"})


# 芯片外部整条文本的精确替换，保持用户指定的大小写和下划线。
_EXTERNAL_EXACT_TEXT_REPLACEMENTS = {
    "OuF": "10μF",
    "Voc": "Vcc",
    "— SPI CS B/WAKE UP": "SPI_CS_B/WAKE_UP",
    "Enable O": "Enable",
    # 仅对芯片外完整文本 EO 作精确替换，保留其他包含 EO 的名称。
    "EO": "E",
    # 仅修正这六条完整文本中的空心端点误读，不通用删除其它名称末尾的 O。
    "VCC O": "VCC",
    "PWDN O": "PWDN",
    "vccO": "VCC",
    "PWDNO": "PWDN",
    "OUTO": "OUT",
    "GNDO": "GND",
}


# 外部文本最后一轮精确替换；结果不再交给前面的删除规则处理。
_EXTERNAL_FINAL_TEXT_REPLACEMENTS = {
    "ow": "w",
    "IN1 O": "IN1",
    "0 Flag 1": "Flag 1",
    "0 Flag 2": "Flag 2",
    "0 Flag 3": "Flag 3",
}


def _is_external_leading_dash_candidate(value: str) -> bool:
    """函数_is_external_leading_dash_candidate：执行对应的数据处理逻辑。"""
    if len(value) < 2 or value[0] != "-":
        return False
    second = value[1]
    return (
        ("A" <= second <= "Z")
        or ("a" <= second <= "z")
        or (not second.isalnum() and not second.isspace())
    )


def normalize_ocr_text(
    text: str,
    *,
    apply_external_leading_dash: bool = False,
) -> Dict[str, object]:
    """函数normalize_ocr_text：执行对应的数据处理逻辑。"""
    raw_text = "" if text is None else str(text)
    stripped_text = raw_text.strip()
    normalized_text = stripped_text
    corrections: List[str] = []

    if apply_external_leading_dash and _is_external_leading_dash_candidate(
        normalized_text
    ):
        normalized_text = normalized_text[1:]
        corrections.append("external_filter:leading_dash")

    before_nfkc = normalized_text
    normalized_text = unicodedata.normalize("NFKC", normalized_text)
    if normalized_text != before_nfkc:
        corrections.append("unicode:NFKC")

    if normalized_text.startswith("_") and len(normalized_text) > 1:
        normalized_text = "-" + normalized_text[1:]
        corrections.append("graphic_confusion:leading_underscore_to_minus")

    if normalized_text == "Q.1 muF":
        normalized_text = "0.1μF"
        corrections.append("special_case:Q.1_muF->0.1μF")

    def replace_q(match: re.Match) -> str:
        corrections.append("numeric_unit:Q->Ohm")
        return f"{match.group('value')}{_CANONICAL_OHM_UNIT}"

    def replace_zero_ohm(match: re.Match) -> str:
        corrections.append("numeric_unit:0hm->Ohm")
        return f"{match.group('value')}{_CANONICAL_OHM_UNIT}"

    normalized_text = _Q_AS_OHM.sub(replace_q, normalized_text)
    normalized_text = _ZERO_AS_O_IN_OHM.sub(replace_zero_ohm, normalized_text)

    without_leading_noise = _LEADING_VALUE_PUNCTUATION.sub("", normalized_text)
    if without_leading_noise != normalized_text:
        normalized_text = without_leading_noise.strip()
        corrections.append("graphic_noise:leading_punctuation")

    trailing_match = _TRAILING_COMPONENT_NOISE.fullmatch(normalized_text)
    if trailing_match:
        normalized_text = trailing_match.group("label").upper()
        corrections.append("graphic_noise:trailing_dollar")

    canonical_pin = _COMMON_PIN_CANONICAL.get(normalized_text.upper())
    if canonical_pin and canonical_pin != normalized_text:
        normalized_text = canonical_pin
        corrections.append("semantic_case:common_pin")

    return {
        "raw_text": raw_text,
        "normalized_text": normalized_text,
        "corrections": corrections,
    }


def _remove_repeated_boundary_chars(value: str, chars: Iterable[str]) -> str:
    """函数_remove_repeated_boundary_chars：执行对应的数据处理逻辑。"""
    allowed = set(chars)
    while value and (value[0] in allowed or value[-1] in allowed):
        while value and value[0] in allowed:
            value = value[1:]
        while value and value[-1] in allowed:
            value = value[:-1]
    return value


def _remove_all(value: str, token: str) -> str:
    if not token:
        return value
    return value.replace(token, "")


def apply_context_text_filters(
    text: str,
    *,
    inside_chip: bool,
    state: str = "",
    ocr_source: str = "",
) -> Dict[str, object]:
    """函数apply_context_text_filters：执行对应的数据处理逻辑。"""
    value = "" if text is None else str(text).strip()
    corrections: List[str] = []

    def mark(name: str) -> None:
        if name not in corrections:
            corrections.append(name)

    # 处理OCR文本结果
    # 处理OCR文本结果
    if value in {"x", "X"} and state == "high-resolution" and ocr_source in {
        "highres_chip_recognizer", "chip_pins_fix",
    }:
        return {
            "text": "",
            "corrections": ["external_filter:delete_highres_x"],
            "deleted": True,
            "reason": "highres_x",
        }

    if inside_chip:
        if value == ":":
            return {
                "text": "",
                "corrections": corrections + ["internal_filter:delete_colon"],
                "deleted": True,
                "reason": "internal_colon",
            }

        before = value
        value = _remove_repeated_boundary_chars(value, "[!]")
        if value != before:
            mark("internal_filter:boundary_brackets")
        return {
            "text": value,
            "corrections": corrections,
            "deleted": not bool(value),
            "reason": "empty_after_internal_filter" if not value else "",
        }

    # 设置当前处理参数
    before = value
    value = _remove_repeated_boundary_chars(value, "<[!]:|")
    if value != before:
        mark("external_filter:boundary_noise")

    # 设置当前处理参数
    q_variants = {"Q.1μF", "Q.1muF", "Q.1 muF", "q.1μF"}
    if value in q_variants:
        value = "0.1μF"
        mark("external_filter:Q.1uF_to_0.1μF")

    exact_delete = {
        "w", "W", "7/77", "7///", "77/7", "7777", "olo", "o", "O",
        "H", "wl", "Hii", "Hli", "Hl", "(L",
    }
    if value in exact_delete:
        return {
            "text": "",
            "corrections": corrections + ["external_filter:delete_exact_text"],
            "deleted": True,
            "reason": f"external_exact_delete:{value}",
        }

    # 根据条件进行判断
    # 根据条件进行判断
    if value.startswith("_"):
        value = "-" + value[1:]
        mark("external_filter:leading_underscore_to_minus")

    if len(value) == 1 and value in {"c", "C"} and state == "medium confidence":
        return {
            "text": "",
            "corrections": corrections + ["external_filter:delete_medium_c"],
            "deleted": True,
            "reason": "external_medium_c",
        }

    arrow_before = value
    value = _remove_all(value, "←→")
    value = _remove_all(value, "←")
    value = _remove_all(value, "→")
    if value != arrow_before:
        mark("external_filter:arrow_noise")

    if value and value[0] in {"o", "O"} and len(value) >= 2 and value[1].isspace():
        value = value[1:]
        mark("external_filter:leading_o_before_whitespace")

    if value == "m" and state == "medium confidence":
        return {
            "text": "",
            "corrections": corrections + ["external_filter:delete_medium_m"],
            "deleted": True,
            "reason": "external_medium_m",
        }
    if value == "0" and state == "medium confidence":
        return {
            "text": "",
            "corrections": corrections + ["external_filter:delete_medium_zero"],
            "deleted": True,
            "reason": "external_medium_zero",
        }

    value, count = re.subn(r"(W|w)R(?=\d)", "R", value)
    if count:
        mark("external_filter:leading_WR_to_R")

    value, count = re.subn(r"(?<=\d)[oO](?![A-Za-zΩ])", "", value)
    if count:
        mark("external_filter:o_after_digits")

    if value == "M" and state == "medium confidence":
        return {
            "text": "",
            "corrections": corrections + ["external_filter:delete_medium_M"],
            "deleted": True,
            "reason": "external_medium_M",
        }

    value = value.strip()
    duplicate_pf = _EXTERNAL_DUPLICATE_PF.fullmatch(value)
    if duplicate_pf:
        value = f"{duplicate_pf.group('value')}pF"
        mark("external_filter:duplicate_p_in_pF")
    # 先完成箭头、边界噪声和空白清理，再匹配外部文本的精确替换规则。
    replacement = _EXTERNAL_EXACT_TEXT_REPLACEMENTS.get(value)
    if replacement is not None:
        mark(f"external_filter:exact_text:{value}->{replacement}")
        value = replacement

    # 新增规则放在所有外部清理和已有替换之后，特别保留 ow 修正得到的 w。
    replacement = _EXTERNAL_FINAL_TEXT_REPLACEMENTS.get(value)
    if replacement is not None:
        mark(f"external_filter:final_exact_text:{value}->{replacement}")
        value = replacement

    return {
        "text": value,
        "corrections": corrections,
        "deleted": not bool(value),
        "reason": "empty_after_external_filter" if not value else "",
    }
