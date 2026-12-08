"""Cac buoc lam sach du lieu: lop truu tuong BuocLamSach va cac lop con (moi lop mot khuyet tat).

Thu tu ap dung do BoLamSach quyet dinh, cac buoc va tham so doc tu muc `lam_sach` trong
cau_hinh.yaml. Moi buoc tu dem duoc so o/dong "con van de" (dem_van_de) de thong_ke_lam_sach
so sanh bang truoc va bang sau.
"""
import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .cau_hinh import CauHinh
from .lop_co_so import LoiCauHinh, ThieuCotError

KHOA_THONG_KE = ("gia_tri_thieu", "ban_ghi_trung", "kieu_sai", "danh_muc_chuan_hoa")
CACH_CHUAN_HOA_CHU = ("giu_nguyen", "viet_hoa", "viet_thuong", "viet_hoa_dau_tu")
CACH_XU_LY_THIEU = ("loai_bo", "gia_tri_mac_dinh", "tu_dien_thay_the")
NHAT_KY = logging.getLogger("chay.lam_sach")


# ---------------------------------------------------------------- ham dung chung (noi bo)
def _kiem_tra_cot(df: pd.DataFrame, cac_cot: list[str], noi: str) -> None:
    """Bao ThieuCotError neu bang thieu cot; thong bao ghi ro buoc gap loi va moi cot thieu."""
    cot_thieu = [cot for cot in cac_cot if cot not in df.columns]
    if cot_thieu:
        raise ThieuCotError(f"{noi}: bang thieu cot bat buoc {cot_thieu}")


def _la_thieu_ngam(gia_tri: object, gia_tri_ngam: tuple[str, ...]) -> bool:
    """True neu o la thieu ngam: chuoi nam trong gia_tri_ngam (sau khi cat khoang trang)
    hoac danh sach rong."""
    if isinstance(gia_tri, str):
        return gia_tri.strip() in gia_tri_ngam
    return isinstance(gia_tri, (list, tuple)) and len(gia_tri) == 0


def _mat_na_thieu(cot: pd.Series, gia_tri_ngam: tuple[str, ...]) -> pd.Series:
    """Mat na True o moi o thieu: NaN that hoac thieu ngam (chuoi rong, `\\N`, danh sach rong)."""
    return cot.isna() | cot.map(lambda x: _la_thieu_ngam(x, gia_tri_ngam)).astype(bool)


def _la_so(gia_tri: object) -> bool:
    """True neu gia_tri la so (int/float, khong tinh bool)."""
    return isinstance(gia_tri, (int, float, np.integer, np.floating)) and not isinstance(
        gia_tri, (bool, np.bool_))


def _khac_nhau(truoc: object, sau: object) -> bool:
    """So sanh hai o, coi hai o thieu la bang nhau va so sanh duoc ca danh sach."""
    if isinstance(truoc, list) or isinstance(sau, list):
        return truoc != sau
    if pd.isna(truoc) and pd.isna(sau):
        return False
    return bool(truoc != sau)

