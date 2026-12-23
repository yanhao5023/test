#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-dependency loader and shape parser for:
  《昇腾A5算子_按模型与Shape展开采集表.xlsx》 (Sheet2: A5展开明细（未合并）)

Parses all 18,039 concrete rows across 118 operators, 9 categories, and 8 dtypes
(including split W4A8-INT4 and W4A8-MXFP) into strongly-typed CaseSpec + ParsedShape.
"""

from __future__ import annotations

import os
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
COL_RE = re.compile(r"^([A-Z]+)")


def _col_to_idx(col_str: str) -> int:
    n = 0
    for ch in col_str:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _parse_num_k(tok: str) -> int:
    tok = tok.strip()
    if tok.upper().endswith("K"):
        return int(round(float(tok[:-1]) * 1024))
    return int(tok)


@dataclass
class ParsedShape:
    kind: str  # gemm | moe | attn_pd | attn_s | lin_attn_pd | lin_attn_s | kv_read | vec_2d | vec_3d | comm_a2a | topk_v | mhc_pre | mhc_3d | megamoe | audio_mel | alibi | patch_3d | raw
    raw: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseSpec:
    row_id: int          # 1-based data row index in Sheet2
    cat: str
    op: str
    dtype: str
    api: str
    model: str
    source: str          # 9模型实表 | 原表基准
    x_axis: str
    x_val: str
    stage: str
    shape: str
    ecosystem: str
    loc: str
    parsed: ParsedShape
    models_matched: str = ""  # populated when deduplicated


def _parse_head_cfg(cfg: str) -> Dict[str, Any]:
    """Parse attention head config like '8头/1KV×D256', '64头×qk512+v512', '16V/4K×D128', '32头×d_I128', 'D2048'."""
    cfg = cfg.strip()
    out: Dict[str, Any] = {"cfg": cfg}

    # 1. Qwen GDN: 16V/4K×D128
    m = re.match(r"^(\d+)V/(\d+)K×D(\d+)$", cfg)
    if m:
        out.update(hv=int(m.group(1)), hk=int(m.group(2)), hq=int(m.group(1)), hkv=int(m.group(2)), d=int(m.group(3)))
        return out

    # 2. GQA: 8头/1KV×D256
    m = re.match(r"^(\d+)头/(\d+)KV×D(\d+)$", cfg)
    if m:
        out.update(hq=int(m.group(1)), hkv=int(m.group(2)), d=int(m.group(3)), dqk=int(m.group(3)), dv=int(m.group(3)))
        return out

    # 3. MLA: 64头×qk512+v512 or 32头×qk192+v128 or 64头×qk576+v512
    m = re.match(r"^(\d+)头×qk(\d+)\+v(\d+)$", cfg)
    if m:
        out.update(hq=int(m.group(1)), hkv=1, dqk=int(m.group(2)), dv=int(m.group(3)), d=int(m.group(2)))
        return out

    # 4. Indexer: 32头×d_I128
    m = re.match(r"^(\d+)头×d_I(\d+)$", cfg)
    if m:
        out.update(hq=int(m.group(1)), hkv=1, d=int(m.group(2)), dqk=int(m.group(2)), dv=int(m.group(2)))
        return out

    # 5. Standard MHA/DSA/KDA: 32头×D128 or 64头×D512
    m = re.match(r"^(\d+)头×D(\d+)$", cfg)
    if m:
        hq = int(m.group(1))
        out.update(hq=hq, hkv=max(1, hq // 4) if hq >= 8 else hq, d=int(m.group(2)), dqk=int(m.group(2)), dv=int(m.group(2)))
        return out

    # 6. Conv1d / Mamba channel: D2048
    m = re.match(r"^D(\d+)$", cfg)
    if m:
        out.update(d=int(m.group(1)))
        return out

    return out


def parse_concrete_shape(shape: str, cat: str, op: str) -> ParsedShape:
    """Parse every concrete shape string in Sheet2 Col J into structured parameters."""
    s = shape.strip()

    # 1. MoE Grouped GEMM: E48×M3072×4608×5120
    m = re.match(r"^E(\d+)×M(\d+)×(\d+)×(\d+)$", s)
    if m:
        return ParsedShape("moe", s, dict(E=int(m.group(1)), M=int(m.group(2)), N=int(m.group(3)), K=int(m.group(4))))

    # 2. MegaMoE: M2048×H7168×I3072×384
    m = re.match(r"^M(\d+)×H(\d+)×I(\d+)×(\d+)$", s)
    if m:
        return ParsedShape("megamoe", s, dict(M=int(m.group(1)), H=int(m.group(2)), I=int(m.group(3)), E=int(m.group(4))))

    # 3. mHC pre mix: M4096×4×5120 → 4096×5120
    m = re.match(r"^M(\d+)×(\d+)×(\d+)\s*→\s*(\d+)×(\d+)$", s)
    if m:
        return ParsedShape("mhc_pre", s, dict(M=int(m.group(1)), hc_mult=int(m.group(2)), H=int(m.group(3))))

    # 4. mHC prenorm / post / Engram 3D: M4096×24×20480 or M4096×4×5120 or M4096×8×256
    m = re.match(r"^M(\d+)×(\d+)×(\d+)$", s)
    if m:
        return ParsedShape("mhc_3d", s, dict(M=int(m.group(1)), d1=int(m.group(2)), d2=int(m.group(3))))

    # 5. M<num>×V<num> (DeepSelect TopK)
    m = re.match(r"^M(\d+)×V(\d+)$", s)
    if m:
        return ParsedShape("topk_v", s, dict(M=int(m.group(1)), V=int(m.group(2))))

    # 6. M<num>×<dim> (C2 compressor / Engram 2D)
    m = re.match(r"^M(\d+)×(\d+)$", s)
    if m:
        return ParsedShape("vec_2d", s, dict(M=int(m.group(1)), H=int(m.group(2))))

    # 7. Attention Prefill/Decode with B×Sq×Skv×<cfg>: B4×Sq1024×Skv1024×8头/1KV×D256
    m = re.match(r"^B(\d+)×Sq(\d+)×Skv(\d+K?)×(.+)$", s)
    if m:
        p = dict(B=int(m.group(1)), Sq=int(m.group(2)), Skv=_parse_num_k(m.group(3)))
        p.update(_parse_head_cfg(m.group(4)))
        return ParsedShape("attn_pd", s, p)

    # 8. Attention Sq×Skv×<cfg> (FlashMLA sparse / Cross Attention): Sq512×Skv8192×64头×D512
    m = re.match(r"^Sq(\d+)×Skv(\d+K?)×(.+)$", s)
    if m:
        p = dict(B=1, Sq=int(m.group(1)), Skv=_parse_num_k(m.group(2)))
        p.update(_parse_head_cfg(m.group(3)))
        return ParsedShape("attn_pd", s, p)

    # 9. Linear Attention / Conv1d Prefill or Decode: B4×S1024×12头×D128 or B64×Sq1×12头×D128 or B4×S1024×D3072
    m = re.match(r"^B(\d+)×(S|Sq)(\d+)×(.+)$", s)
    if m:
        is_dec = m.group(2) == "Sq"
        p = dict(B=int(m.group(1)), S=int(m.group(3)), Sq=int(m.group(3)), is_decode=is_dec)
        p.update(_parse_head_cfg(m.group(4)))
        return ParsedShape("lin_attn_pd", s, p)

    # 10. KV Cache Read / Gather: B64×Skv131072×576
    m = re.match(r"^B(\d+)×Skv(\d+K?)×(\d+)$", s)
    if m:
        return ParsedShape("kv_read", s, dict(B=int(m.group(1)), Skv=_parse_num_k(m.group(2)), D=int(m.group(3))))

    # 11. Single-seq Attention / Conv / Mamba: S4096×32头×D128 or S4096×D2048
    m = re.match(r"^S(\d+)×(.+)$", s)
    if m:
        p = dict(B=1, S=int(m.group(1)), Sq=int(m.group(1)), Skv=int(m.group(1)))
        p.update(_parse_head_cfg(m.group(2)))
        return ParsedShape("attn_s", s, p)

    # 12. All2All / DeepEP: 4096×top8×5120
    m = re.match(r"^(\d+)×top(\d+)×(\d+)$", s)
    if m:
        return ParsedShape("comm_a2a", s, dict(M=int(m.group(1)), topk=int(m.group(2)), H=int(m.group(3))))

    # 13. Three plain integers: M×N×K (GEMM) or 1×S×1024 (Patch Merge/Pixel Shuffle) or 1×80×T (Audio Mel) or 1×32×S (ALiBi) or M×H×D (QK-Norm/LayerNorm/NGram)
    m = re.match(r"^(\d+)×(\d+)×(\d+)$", s)
    if m:
        a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if op == "音频 Mel 前端":
            return ParsedShape("audio_mel", s, dict(B=a, n_mels=b, T_frames=c))
        if op == "ALiBi 位置偏置":
            return ParsedShape("alibi", s, dict(B=a, H=b, S=c))
        if op in ("Patch Merge", "Pixel Shuffle / 视觉下采样"):
            return ParsedShape("patch_3d", s, dict(B=a, S=b, D=c))
        if cat in ("Vector", "Memory") and op in ("LayerNorm", "Q/K per-head Norm", "N-Gram 查表"):
            return ParsedShape("vec_3d", s, dict(M=a, d1=b, d2=c))
        return ParsedShape("gemm", s, dict(M=a, N=b, K=c))

    # 14. Two plain integers: M×H (Vector / Quant / Memory / Comm)
    m = re.match(r"^(\d+)×(\d+)$", s)
    if m:
        return ParsedShape("vec_2d", s, dict(M=int(m.group(1)), H=int(m.group(2))))

    return ParsedShape("raw", s, {})


def load_expanded_excel(
    xlsx_path: str,
    sheet_idx: int = 1,  # Sheet2: A5展开明细（未合并）
    dedup: bool = True,
) -> List[CaseSpec]:
    """Read Sheet2 from 《昇腾A5算子_按模型与Shape展开采集表.xlsx》."""
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"Excel file not found: {xlsx_path}")

    with zipfile.ZipFile(xlsx_path, "r") as z:
        ss: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            with z.open("xl/sharedStrings.xml") as f:
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag.endswith("}si"):
                        ss.append("".join(t.text or "" for t in elem.iter() if t.tag.endswith("}t")))
                        elem.clear()

        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        sheets = wb.findall(".//m:sheet", NS)
        if sheet_idx >= len(sheets):
            sheet_idx = 0
        rid = sheets[sheet_idx].attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        tgt = rmap[rid].lstrip("/")
        if not tgt.startswith("xl/"):
            tgt = "xl/" + tgt

        headers: Optional[List[str]] = None
        cases: List[CaseSpec] = []
        row_num = 0

        with z.open(tgt) as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag.endswith("}row"):
                    row_map: Dict[int, str] = {}
                    max_c = -1
                    for c in elem:
                        if not c.tag.endswith("}c"):
                            continue
                        ref = c.attrib.get("r", "")
                        cm = COL_RE.match(ref)
                        ci = _col_to_idx(cm.group(1)) if cm else (max_c + 1)
                        if ci > max_c:
                            max_c = ci
                        t = c.attrib.get("t")
                        val = ""
                        if t == "s":
                            for ch in c:
                                if ch.tag.endswith("}v") and ch.text is not None:
                                    val = ss[int(ch.text)]
                                    break
                        elif t == "inlineStr":
                            val = "".join(x.text or "" for x in c.iter() if x.tag.endswith("}t"))
                        else:
                            for ch in c:
                                if ch.tag.endswith("}v") and ch.text is not None:
                                    val = ch.text
                                    break
                        row_map[ci] = val
                    if max_c >= 0:
                        arr = [row_map.get(i, "").strip() for i in range(max_c + 1)]
                        if headers is None:
                            headers = arr
                        else:
                            row_num += 1
                            # Pad to 13 cols: A..M
                            while len(arr) < 13:
                                arr.append("")
                            cat, op, dtype, api, model, source, x_axis, x_val, stage, shape, _backend, eco, loc = arr[:13]
                            if not op or not shape:
                                elem.clear()
                                continue
                            parsed = parse_concrete_shape(shape, cat, op)
                            cases.append(CaseSpec(
                                row_id=row_num,
                                cat=cat,
                                op=op,
                                dtype=dtype,
                                api=api,
                                model=model,
                                source=source,
                                x_axis=x_axis,
                                x_val=x_val,
                                stage=stage,
                                shape=shape,
                                ecosystem=eco,
                                loc=loc,
                                parsed=parsed,
                                models_matched=model,
                            ))
                    elem.clear()

    if not dedup:
        return cases

    # Deduplicate by (cat, op, dtype, shape) while keeping all matched model labels
    seen: Dict[Tuple[str, str, str, str], CaseSpec] = {}
    out: List[CaseSpec] = []
    for c in cases:
        key = (c.cat, c.op, c.dtype, c.shape)
        if key not in seen:
            seen[key] = c
            out.append(c)
        else:
            existing = seen[key]
            # Prefer 9模型实表 metadata over 原表基准 if both collide
            if existing.source != "9模型实表" and c.source == "9模型实表":
                existing.source = "9模型实表"
                existing.model = c.model
            if c.model and c.model not in existing.models_matched.split(" | "):
                existing.models_matched = f"{existing.models_matched} | {c.model}"
    return out
