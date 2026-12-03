"""Kiem thu cho lam_sach.py: lop truu tuong BuocLamSach va lop con BuocBoTrung."""

import pandas as pd
import pytest

from khung_gio_tv.lam_sach import BuocBoTrung, BuocLamSach
from khung_gio_tv.lop_co_so import LoiCauHinh, ThieuCotError


@pytest.fixture
def bang_mau() -> pd.DataFrame:
    """Bang 5 dong: tt1 xuat hien 2 lan (dong a, c); hai dong d, e khong co ma IMDb."""
    return pd.DataFrame({
        "ma_imdb": ["tt1", "tt2", "tt1", None, None],
        "ten": ["a", "b", "c", "d", "e"],
    })


# ----------------------------------------------------------------- BuocLamSach (lop truu tuong)
def test_buoc_lam_sach_khong_tao_truc_tiep_duoc():
    """Lop truu tuong khong tao doi tuong truc tiep duoc."""
    with pytest.raises(TypeError):
        BuocLamSach()


def test_buoc_lam_sach_lop_con_quen_cai_de_khong_tao_duoc():
    """Lop con khong cai de ap_dung thi cung khong tao duoc doi tuong."""
    class BuocQuenCaiDe(BuocLamSach):
        pass

    with pytest.raises(TypeError):
        BuocQuenCaiDe()


def test_buoc_bo_trung_la_mot_buoc_lam_sach():
    """BuocBoTrung phai la mot BuocLamSach (quan he ke thua)."""
    assert isinstance(BuocBoTrung(["ma_imdb"]), BuocLamSach)


# ----------------------------------------------------------------- BuocBoTrung: truong hop thuong
def test_buoc_bo_trung_giu_ban_dau_tien(bang_mau):
    """Mac dinh giu ban dau tien trong nhom trung."""
    kq = BuocBoTrung(["ma_imdb"]).ap_dung(bang_mau)
    assert kq["ten"].tolist() == ["a", "b", "d", "e"]


def test_buoc_bo_trung_giu_ban_cuoi_cung(bang_mau):
    """Voi giu="last" thi giu ban cuoi cung trong nhom trung."""
    kq = BuocBoTrung(["ma_imdb"], giu="last").ap_dung(bang_mau)
    assert kq["ten"].tolist() == ["b", "c", "d", "e"]


def test_buoc_bo_trung_nhieu_cot_khoa_chi_bo_khi_trung_ca_hai():
    """Khoa gom hai cot: chi coi la trung khi ca hai cot cung giong."""
    bang = pd.DataFrame({"x": [1, 1, 1], "y": ["p", "p", "q"]})
    kq = BuocBoTrung(["x", "y"]).ap_dung(bang)
    assert kq["y"].tolist() == ["p", "q"]


def test_buoc_bo_trung_danh_lai_chi_so_tu_0(bang_mau):
    """Ket qua co chi so dong 0, 1, 2... lien tuc."""
    kq = BuocBoTrung(["ma_imdb"]).ap_dung(bang_mau)
    assert kq.index.tolist() == [0, 1, 2, 3]


# ----------------------------------------------------------------- BuocBoTrung: yeu cau cua de
def test_buoc_bo_trung_khong_sua_bang_dau_vao(bang_mau):
    """Bang dau vao nguyen ven va ket qua la mot doi tuong moi."""
    goc = bang_mau.copy()
    kq = BuocBoTrung(["ma_imdb"]).ap_dung(bang_mau)
    pd.testing.assert_frame_equal(bang_mau, goc)
    assert kq is not bang_mau


def test_buoc_bo_trung_chay_hai_lan_cho_ket_qua_bang_nhau(bang_mau):
    """Goi hai lan tren cung bang cho hai ket qua bang nhau."""
    buoc = BuocBoTrung(["ma_imdb"])
    pd.testing.assert_frame_equal(buoc.ap_dung(bang_mau), buoc.ap_dung(bang_mau))


def test_buoc_bo_trung_ap_dung_lai_len_ket_qua_khong_doi(bang_mau):
    """Bang da bo trung thi bo trung them lan nua khong con gi de bo."""
    buoc = BuocBoTrung(["ma_imdb"])
    da_sach = buoc.ap_dung(bang_mau)
    pd.testing.assert_frame_equal(buoc.ap_dung(da_sach), da_sach)


# ----------------------------------------------------------------- BuocBoTrung: ca bien
def test_buoc_bo_trung_dong_thieu_khoa_khong_bi_coi_la_trung(bang_mau):
    """Hai dong cung thieu ma IMDb van duoc giu ca hai, khong gop thanh mot."""
    kq = BuocBoTrung(["ma_imdb"]).ap_dung(bang_mau)
    assert kq["ma_imdb"].isna().sum() == 2


def test_buoc_bo_trung_cot_khoa_toan_gia_tri_thieu():
    """Cot khoa toan thieu: khong dong nao bi coi la ban sao nen khong mat dong nao."""
    bang = pd.DataFrame({"ma_imdb": [None, None, None], "ten": ["a", "b", "c"]})
    kq = BuocBoTrung(["ma_imdb"]).ap_dung(bang)
    assert len(kq) == 3


def test_buoc_bo_trung_bang_rong_giu_nguyen_cac_cot():
    """Bang rong (co cot, khong co dong) thi tra ve bang rong cung cac cot."""
    bang = pd.DataFrame({"ma_imdb": [], "ten": []})
    kq = BuocBoTrung(["ma_imdb"]).ap_dung(bang)
    assert len(kq) == 0
    assert kq.columns.tolist() == ["ma_imdb", "ten"]


def test_buoc_bo_trung_thieu_cot_dinh_danh_bao_loi_thieu_cot():
    """Bang khong co cot khoa thi nem ThieuCotError, thong bao co ten cot."""
    bang = pd.DataFrame({"ten": ["a", "b"]})
    with pytest.raises(ThieuCotError) as loi:
        BuocBoTrung(["ma_imdb"]).ap_dung(bang)
    assert "ma_imdb" in str(loi.value)


def test_buoc_bo_trung_bang_khong_cot_bao_loi_thieu_cot():
    """Bang hoan toan khong co cot cung la bang thieu cot khoa."""
    with pytest.raises(ThieuCotError):
        BuocBoTrung(["ma_imdb"]).ap_dung(pd.DataFrame())


# ----------------------------------------------------------------- BuocBoTrung: cau hinh
def test_buoc_bo_trung_khoa_dinh_danh_rong_bao_loi_cau_hinh():
    """Khong co cot khoa nao thi khong the xac dinh ban ghi trung."""
    with pytest.raises(LoiCauHinh):
        BuocBoTrung([])


@pytest.mark.parametrize("gia_tri", ["mid", "", "FIRST", None])
def test_buoc_bo_trung_giu_khong_hop_le_bao_loi_cau_hinh(gia_tri):
    """Chi chap nhan giu la "first" hoac "last"."""
    with pytest.raises(LoiCauHinh):
        BuocBoTrung(["ma_imdb"], giu=gia_tri)


def test_buoc_bo_trung_khoa_dinh_danh_tra_ve_ban_sao():
    """Sua danh sach lay tu property khong lam doi cau hinh cua buoc."""
    buoc = BuocBoTrung(["ma_imdb"])
    buoc.khoa_dinh_danh.append("khac")
    assert buoc.khoa_dinh_danh == ["ma_imdb"]


def test_buoc_bo_trung_repr_co_ten_lop_va_khoa():
    """repr dung de ghi nhat ky nen phai co ten lop va cot khoa."""
    chuoi = repr(BuocBoTrung(["ma_imdb"], giu="last"))
    assert "BuocBoTrung" in chuoi
    assert "ma_imdb" in chuoi
    assert "last" in chuoi
