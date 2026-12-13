import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml

from khung_gio_tv.bieu_do import ve_bieu_do, ve_khao_sat
from khung_gio_tv.cau_hinh import TEP_CAU_HINH_MAC_DINH, CauHinh
from khung_gio_tv.lop_co_so import LoiDuLieu

TEN_HINH = ["h1_nhiet_khung_gio.png", "h2_tho_va_dieu_chinh.png", "h3_co_cau_mang.png",
            "h4_diem_theo_gio.png", "h5_diem_va_so_phieu.png"]


def tao_cau_hinh(so_show_toi_thieu=2):
    du_lieu = yaml.safe_load(TEP_CAU_HINH_MAC_DINH.read_text(encoding="utf-8"))
    du_lieu["phan_tich"]["so_show_toi_thieu"] = so_show_toi_thieu
    du_lieu["phan_tich"]["nguong_nhom_nho"] = 2
    return CauHinh(du_lieu)


@pytest.fixture
def bang():
    so_dong = 40
    ngay = [["Monday"], ["Tuesday"], ["Saturday"], ["Sunday"]]
    return pd.DataFrame({
        "ma_tvmaze": range(so_dong),
        "quoc_gia_mang": "United States",
        "loai_show": "Scripted",
        "ngay_cong_chieu": pd.Timestamp("2015-01-01"),
        "diem_imdb": np.linspace(5, 9, so_dong),
        "so_phieu": np.arange(so_dong) * 100 + 500,
        "gio_phat": ["20:00", "21:30"] * (so_dong // 2),
        "cac_ngay_phat": [ngay[(i // 2) % 4] for i in range(so_dong)],
        "loai_mang": ["Cable", "Broadcast", "Broadcast", "Cable", "Cable"] * (so_dong // 5),
        "the_loai_tvmaze": [["Drama"], ["Comedy"], ["Crime", "Drama"], []] * (so_dong // 4),
        "the_loai_imdb": "Drama",
    })


def test_tra_ve_dung_danh_sach_tep(bang, tmp_path):
    cac_hinh = ve_bieu_do(bang, tmp_path / "hinh", cau_hinh=tao_cau_hinh())
    assert [p.name for p in cac_hinh] == TEN_HINH
    assert all(p.is_file() and p.stat().st_size > 0 for p in cac_hinh)


def test_khong_ghi_ra_ngoai_thu_muc(bang, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ve_bieu_do(bang, tmp_path / "hinh", cau_hinh=tao_cau_hinh())
    assert [p.name for p in tmp_path.iterdir()] == ["hinh"]
    assert sorted(p.name for p in (tmp_path / "hinh").iterdir()) == TEN_HINH


def test_dong_het_hinh_sau_khi_luu(bang, tmp_path):
    ve_bieu_do(bang, tmp_path, cau_hinh=tao_cau_hinh())
    assert plt.get_fignums() == []


def test_bang_rong_bao_loi(bang, tmp_path):
    with pytest.raises(LoiDuLieu, match="rong"):
        ve_bieu_do(bang.iloc[0:0], tmp_path, cau_hinh=tao_cau_hinh())


def test_loc_het_series_bao_loi(bang, tmp_path):
    with pytest.raises(LoiDuLieu, match="loc pham vi"):
        ve_bieu_do(bang.assign(loai_show="Reality"), tmp_path, cau_hinh=tao_cau_hinh())


def test_khong_khung_nao_du_series_bao_loi(bang, tmp_path):
    with pytest.raises(LoiDuLieu, match="khong khung nao"):
        ve_bieu_do(bang, tmp_path, cau_hinh=tao_cau_hinh(so_show_toi_thieu=1000))


def test_ve_khao_sat(bang, tmp_path):
    tep = ve_khao_sat(bang, tmp_path, cau_hinh=tao_cau_hinh())
    assert tep.name == "khao_sat_gio_the_loai.png"
    assert tep.is_file()
