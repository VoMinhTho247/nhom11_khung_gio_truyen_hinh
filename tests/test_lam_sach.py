"""Kiem thu lam_sach.py: cac buoc, BoLamSach, lam_sach, thong_ke_lam_sach (cau hinh gia)."""
from types import SimpleNamespace

import pandas as pd
import pytest

from src.khung_gio_tv import lam_sach as mo_dun
from src.khung_gio_tv.lam_sach import (BoLamSach, BuocBoTrung, BuocChuanHoaDanhMuc, BuocEpKieu,
                                       BuocLamSach, BuocXuLyThieu, ThongKeLamSach, lam_sach,
                                       thong_ke_lam_sach)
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

# ------------------------------------------------------------------ cac buoc
def test_ep_kieu_doi_o_sai_thanh_thieu(bang_ban):
    ket_qua = BuocEpKieu(cot_so_nguyen=["nam"], cot_so_thuc=["diem"], gia_tri_ngam=NGAM) \
        .ap_dung(bang_ban)
    assert str(ket_qua["nam"].dtype) == "Int64"
    assert ket_qua["nam"].tolist()[:2] == [2010, 2010]
    assert ket_qua["nam"].isna().sum() == 3           # "\N", "8.5" (le), "abc"
    assert ket_qua["diem"].dtype == "float64"


def test_ep_kieu_khong_sua_dau_vao(bang_ban):
    goc = bang_ban.copy(deep=True)
    BuocEpKieu(cot_so_nguyen=["nam"], gia_tri_ngam=NGAM).ap_dung(bang_ban)
    pd.testing.assert_frame_equal(bang_ban, goc)


def test_ep_kieu_thieu_cot_bao_loi(bang_ban):
    with pytest.raises(ThieuCotError):
        BuocEpKieu(cot_so_nguyen=["khong_co"]).ap_dung(bang_ban)


def test_ep_kieu_khong_khai_bao_cot_bao_loi():
    with pytest.raises(LoiCauHinh):
        BuocEpKieu()


def test_chuan_hoa_gop_bien_the_va_giu_danh_sach(bang_ban):
    ket_qua = BuocChuanHoaDanhMuc(["mang", "the_loai"], gop_bien_the=True).ap_dung(bang_ban)
    assert ket_qua["mang"].tolist()[:3] == ["HBO", "HBO", "HBO"]    # "hbo " gop ve "HBO"
    assert ket_qua["mang"].tolist()[3:] == ["E", "E"]               # "E!" gop ve "E"
    assert ket_qua["the_loai"].tolist()[3] == ["Comedy"]            # van la danh sach


def test_chuan_hoa_mac_dinh_khong_doi_hoa_thuong():
    bang = pd.DataFrame({"mang": ["HBO"]})
    assert BuocChuanHoaDanhMuc(["mang"]).ap_dung(bang)["mang"].iloc[0] == "HBO"


def test_chuan_hoa_cach_chu_sai_bao_loi():
    with pytest.raises(LoiCauHinh):
        BuocChuanHoaDanhMuc(["mang"], chuan_hoa_chu="tuy_tien")


def test_bo_trung_giu_dong_dau_va_dong_thieu_khoa(bang_ban):
    buoc = BuocBoTrung(["ma"])
    ket_qua = buoc.ap_dung(bang_ban)
    assert len(ket_qua) == 4 and buoc.so_dong_da_bo == 1
    assert ket_qua["ma"].isna().sum() == 1            # dong thieu ma khong bi coi la trung


def test_bo_trung_thieu_cot_bao_loi(bang_ban):
    with pytest.raises(ThieuCotError):
        BuocBoTrung(["khong_co"]).ap_dung(bang_ban)


def test_xu_ly_thieu_loai_dong_thieu_ngam(bang_ban):
    buoc = BuocXuLyThieu(["ma", "ten"], gia_tri_ngam=NGAM)
    ket_qua = buoc.ap_dung(bang_ban)
    assert ket_qua["ten"].tolist() == ["A", "A", "B"]  # "\N" va dong thieu ma deu bi loai
    assert buoc.so_dong_da_bo == 2


def test_xu_ly_thieu_cot_toan_thieu_loai_het():
    bang = pd.DataFrame({"ma": [None, None], "ten": ["a", "b"]})
    assert BuocXuLyThieu(["ma"]).ap_dung(bang).empty


def test_xu_ly_thieu_gia_tri_mac_dinh():
    bang = pd.DataFrame({"mang": ["HBO", "", None]})
    buoc = BuocXuLyThieu(["mang"], "gia_tri_mac_dinh", {"mang": "khong_ro"}, gia_tri_ngam=NGAM)
    assert buoc.ap_dung(bang)["mang"].tolist() == ["HBO", "khong_ro", "khong_ro"]


def test_buoc_la_lop_truu_tuong():
    with pytest.raises(TypeError):
        BuocLamSach()


# ------------------------------------------------------------------ BoLamSach
def test_bo_lam_sach_tu_cau_hinh_dung_thu_tu():
    bo = BoLamSach.tu_cau_hinh(SimpleNamespace(lam_sach=MUC_LAM_SACH))
    assert [type(b).__name__ for b in bo.buoc] == [
        "BuocEpKieu", "BuocChuanHoaDanhMuc", "BuocBoTrung", "BuocXuLyThieu"]
    assert len(bo) == 4


def test_bo_lam_sach_rong_hoac_sai_kieu_bao_loi():
    with pytest.raises(LoiCauHinh):
        BoLamSach([])
    with pytest.raises(LoiCauHinh):
        BoLamSach(["khong_phai_buoc"])


def test_cau_hinh_thua_tham_so_bao_loi():
    muc = {"bo_trung": {"khoa_dinh_danh": ["ma"], "tham_so_la": 1}}
    with pytest.raises(LoiCauHinh):
        BoLamSach.tu_cau_hinh(SimpleNamespace(lam_sach=muc))


# ------------------------------------------------------------------ lam_sach
def test_lam_sach_khong_sua_dau_vao_va_bat_bien(bang_ban):
    goc = bang_ban.copy(deep=True)
    lan_1 = lam_sach(bang_ban)
    lan_2 = lam_sach(lan_1)
    pd.testing.assert_frame_equal(bang_ban, goc)
    assert lan_1.astype(str).equals(lan_2.astype(str))        # chay hai lan van nhu mot lan
    assert len(lan_1) == 2                                     # chi con ma 1 va ma 2


def test_lam_sach_bang_rong_giu_cot():
    rong = pd.DataFrame({c: pd.Series(dtype="object")
                         for c in ["ma", "ten", "mang", "the_loai", "nam", "diem"]})
    ket_qua = lam_sach(rong)
    assert ket_qua.empty and list(ket_qua.columns) == list(rong.columns)


def test_lam_sach_thieu_cot_bat_buoc_bao_loi(bang_ban):
    with pytest.raises(ThieuCotError):
        lam_sach(bang_ban.drop(columns=["ma"]))


# ------------------------------------------------------------------ thong_ke_lam_sach
def test_thong_ke_bat_bien_tinh_tay():
    """Bang 4 dong, moi khuyet tat dung 1 lan -> moi khoa thong ke phai bang 1:
    ma trung (dong 2), ten thieu (dong 4), nam la chu "abc" (dong 3), mang "hbo" viet khac."""
    truoc = pd.DataFrame({
        "ma": [1, 1, 2, 3], "ten": ["A", "A", "B", ""], "mang": ["HBO", "HBO", "hbo", "HBO"],
        "the_loai": [["X"]] * 4, "nam": [2010, 2010, "abc", 2011],
        "diem": ["1", "1", "1", "1"]})
    muc = {"gia_tri_thieu_ngam": [""],
           "ep_kieu": {"cot_so_nguyen": ["nam"]},
           "chuan_hoa_danh_muc": {"cot_danh_muc": ["mang"], "gop_bien_the": True},
           "bo_trung": {"khoa_dinh_danh": ["ma"]},
           "xu_ly_thieu": {"cot_bat_buoc": ["ten"], "cach_xu_ly": "loai_bo"}}
    bo = BoLamSach.tu_cau_hinh(SimpleNamespace(lam_sach=muc))
    ket_qua = ThongKeLamSach(bo).so_sanh(truoc, bo.ap_dung(truoc))
    assert ket_qua == {"gia_tri_thieu": 1, "ban_ghi_trung": 1, "kieu_sai": 1,
                       "danh_muc_chuan_hoa": 1}


def test_thong_ke_dung_bon_khoa_nguyen(bang_ban):
    ket_qua = thong_ke_lam_sach(bang_ban, lam_sach(bang_ban))
    assert set(ket_qua) == {"gia_tri_thieu", "ban_ghi_trung", "kieu_sai", "danh_muc_chuan_hoa"}
    assert all(isinstance(v, int) and v >= 0 for v in ket_qua.values())


def test_thong_ke_bang_da_sach_tra_ve_khong(bang_ban):
    sach = lam_sach(bang_ban)
    assert set(thong_ke_lam_sach(sach, lam_sach(sach)).values()) == {0}


def test_thong_ke_thieu_cot_bao_loi(bang_ban):
    with pytest.raises(ThieuCotError):
        thong_ke_lam_sach(bang_ban.drop(columns=["nam"]), bang_ban)


# ------------------------------------------------------------------ chi ra dong co van de
def test_dong_van_de_chi_dung_nhan_chi_muc(bang_ban):
    bang_ban.index = [10, 11, 12, 13, 14]
    bo = BoLamSach.tu_cau_hinh(SimpleNamespace(lam_sach=MUC_LAM_SACH))
    ket_qua = bo.dong_van_de(bang_ban)
    assert ket_qua["ban_ghi_trung"] == [11]
    assert ket_qua["gia_tri_thieu"] == [13, 14]        # thieu ma (13), ten "\N" (14)
    assert ket_qua["kieu_sai"] == [10, 11, 13, 14]     # "2010" chuoi, "8.5", "abc"
    assert ket_qua["danh_muc_chuan_hoa"] == [12, 13]   # "hbo " va "E!"/"Comedy "


def test_dong_van_de_khop_so_dem(bang_ban):
    bo = BoLamSach.tu_cau_hinh(SimpleNamespace(lam_sach=MUC_LAM_SACH))
    for buoc in bo.buoc:
        assert len(buoc.dong_van_de(bang_ban)) <= buoc.dem_van_de(bang_ban)


def test_dong_van_de_bang_rong_va_thieu_cot(bang_ban):
    bo = BoLamSach.tu_cau_hinh(SimpleNamespace(lam_sach=MUC_LAM_SACH))
    assert all(v == [] for v in bo.dong_van_de(bang_ban.iloc[0:0]).values())
    with pytest.raises(ThieuCotError):
        bo.dong_van_de(bang_ban.drop(columns=["ma"]))
