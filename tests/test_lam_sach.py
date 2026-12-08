"""Kiem thu lam_sach.py: cac buoc, BoLamSach, lam_sach, thong_ke_lam_sach (cau hinh gia)."""
from types import SimpleNamespace

import pandas as pd
import pytest

from src.khung_gio_tv import lam_sach as mo_dun

from src.khung_gio_tv.lop_co_so import LoiCauHinh, ThieuCotError

NGAM = ("", "\\N")
MUC_LAM_SACH = {
    "gia_tri_thieu_ngam": ["", "\\N"],
    "ep_kieu": {"cot_so_nguyen": ["nam"], "cot_so_thuc": ["diem"]},
    "chuan_hoa_danh_muc": {"cot_danh_muc": ["mang", "the_loai"], "gop_bien_the": True},
    "bo_trung": {"khoa_dinh_danh": ["ma"]},
    "xu_ly_thieu": {"cot_bat_buoc": ["ma", "ten"], "cach_xu_ly": "loai_bo"},
}


@pytest.fixture(autouse=True)
def cau_hinh_gia(monkeypatch):
    """Thay viec doc cau_hinh.yaml bang cau hinh nho trong bo nho."""
    monkeypatch.setattr(mo_dun, "_doc_cau_hinh_mac_dinh",
                        lambda: SimpleNamespace(lam_sach=MUC_LAM_SACH))


@pytest.fixture
def bang_ban() -> pd.DataFrame:
    """5 dong: 1 trung ma, 1 thieu ma, 1 thieu ten, 1 nam sai kieu, mang viet khac nhau."""
    return pd.DataFrame({
        "ma": [1, 1, 2, None, 3],
        "ten": ["A", "A", "B", "C", "\\N"],
        "mang": ["HBO", "HBO", "hbo ", "E!", "E"],
        "the_loai": [["Drama"], ["Drama"], [], ["Comedy "], ["Comedy"]],
        "nam": ["2010", "2010", "\\N", "8.5", "abc"],
        "diem": ["8.1", "8.1", "", "7", "x"],
    })
