"""Kiem thu cho lam_sach.py: BuocLamSach, BuocBoTrung va BuocEpKieu."""

import pandas as pd
import pytest

from khung_gio_tv.lam_sach import BuocBoTrung, BuocEpKieu, BuocLamSach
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

# ----------------------------------------------------------------- BuocEpKieu: ke thua & thuong
def test_buoc_ep_kieu_la_mot_buoc_lam_sach():
    """BuocEpKieu phai la mot BuocLamSach."""
    assert isinstance(BuocEpKieu(), BuocLamSach)


def test_buoc_ep_kieu_chuyen_dung_kieu_so_ngay_gio():
    """Chuyen dung Int64, float64, datetime64 va giu gio dinh dang HH:MM hop le."""
    bang = pd.DataFrame({
        "so_phieu": ["100", "2500", None],
        "diem_imdb": ["8.5", "7.0", None],
        "ngay_cong_chieu": ["2020-05-01", "2021-12-31", None],
        "gio_phat": [" 21:00 ", "00:30", "23:59"],
    })
    buoc = BuocEpKieu(
        cot_so_nguyen=["so_phieu"],
        cot_so_thuc=["diem_imdb"],
        cot_ngay=["ngay_cong_chieu"],
        cot_gio=["gio_phat"],
    )
    kq = buoc.ap_dung(bang)

    assert str(kq["so_phieu"].dtype) == "Int64"
    assert kq["so_phieu"].iloc[:2].tolist() == [100, 2500]
    assert pd.isna(kq["so_phieu"].iloc[2])

    assert str(kq["diem_imdb"].dtype) == "float64"
    assert kq["diem_imdb"].iloc[:2].tolist() == [8.5, 7.0]

    assert pd.api.types.is_datetime64_any_dtype(kq["ngay_cong_chieu"])
    assert kq["ngay_cong_chieu"].iloc[0] == pd.Timestamp("2020-05-01")

    assert kq["gio_phat"].tolist() == ["21:00", "00:30", "23:59"]
    assert buoc.so_o_loi_kieu == {
        "so_phieu": 0,
        "diem_imdb": 0,
        "ngay_cong_chieu": 0,
        "gio_phat": 0,
    }


def test_buoc_ep_kieu_bat_gia_tri_sai_dinh_dang_va_dem_loi():
    """Gia tri rac, so le o cot nguyen, ngay sai va gio ngoai 00:00-23:59 deu thanh NA."""
    bang = pd.DataFrame({
        "so_phieu": ["100", "khong_ro", "5.5", None],
        "diem_imdb": ["8.5", "loi", None, "7.0"],
        "ngay_cong_chieu": ["2020-05-01", "2024-99-99", None, "2021-12-31"],
        "gio_phat": ["21:00", "25:00", "9pm", ""],
    })
    buoc = BuocEpKieu(
        cot_so_nguyen=["so_phieu"],
        cot_so_thuc=["diem_imdb"],
        cot_ngay=["ngay_cong_chieu"],
        cot_gio=["gio_phat"],
    )
    kq = buoc.ap_dung(bang)

    assert kq["so_phieu"].iloc[1:].isna().all()
    assert pd.isna(kq["diem_imdb"].iloc[1])
    assert pd.isna(kq["ngay_cong_chieu"].iloc[1])
    assert kq["gio_phat"].iloc[1:].isna().all()

    # Chi dem so o loi moi phat sinh, khong dem nham cac o von da la None
    assert buoc.so_o_loi_kieu == {
        "so_phieu": 2,
        "diem_imdb": 1,
        "ngay_cong_chieu": 1,
        "gio_phat": 3,
    }


# ----------------------------------------------------------------- BuocEpKieu: yeu cau cua de
def test_buoc_ep_kieu_khong_sua_bang_dau_vao():
    """Bang dau vao giu nguyen va ket qua la doi tuong moi."""
    bang = pd.DataFrame({"diem_imdb": ["8.0", "9.0"], "gio_phat": ["20:00", "21:00"]})
    goc = bang.copy()
    kq = BuocEpKieu(cot_so_thuc=["diem_imdb"], cot_gio=["gio_phat"]).ap_dung(bang)
    pd.testing.assert_frame_equal(bang, goc)
    assert kq is not bang


def test_buoc_ep_kieu_ap_dung_hai_lan_cho_ket_qua_nhu_nhau():
    """Tinh bat bien: chay hai lan tren cung dau vao cho ket qua trung khop."""
    bang = pd.DataFrame({"so_phieu": ["10", "sai"], "gio_phat": ["20:00", "99:99"]})
    buoc = BuocEpKieu(cot_so_nguyen=["so_phieu"], cot_gio=["gio_phat"])
    pd.testing.assert_frame_equal(buoc.ap_dung(bang), buoc.ap_dung(bang))


# ----------------------------------------------------------------- BuocEpKieu: ca bien
def test_buoc_ep_kieu_bang_rong_giu_nguyen_cau_truc():
    """Bang 0 dong van ep kieu cot dung chuan ma khong loi."""
    bang = pd.DataFrame({"so_phieu": [], "diem_imdb": [], "gio_phat": []})
    buoc = BuocEpKieu(
        cot_so_nguyen=["so_phieu"],
        cot_so_thuc=["diem_imdb"],
        cot_gio=["gio_phat"],
    )
    kq = buoc.ap_dung(bang)
    assert len(kq) == 0
    assert str(kq["so_phieu"].dtype) == "Int64"
    assert str(kq["diem_imdb"].dtype) == "float64"


def test_buoc_ep_kieu_cot_toan_gia_tri_thieu():
    """Cot toan None khong phat sinh loi ep kieu."""
    bang = pd.DataFrame({
        "so_phieu": [None, None],
        "diem_imdb": [None, None],
        "ngay_cong_chieu": [None, None],
        "gio_phat": [None, None],
    })
    buoc = BuocEpKieu(
        cot_so_nguyen=["so_phieu"],
        cot_so_thuc=["diem_imdb"],
        cot_ngay=["ngay_cong_chieu"],
        cot_gio=["gio_phat"],
    )
    kq = buoc.ap_dung(bang)
    assert all(kq[c].isna().all() for c in bang.columns)
    assert all(v == 0 for v in buoc.so_o_loi_kieu.values())


def test_buoc_ep_kieu_thieu_cot_bao_loi():
    """Bang thieu cot da khai bao thi nem ThieuCotError kem ten cot."""
    bang = pd.DataFrame({"diem_imdb": ["8.0"]})
    with pytest.raises(ThieuCotError, match="gio_phat"):
        BuocEpKieu(cot_gio=["gio_phat"]).ap_dung(bang)


# ----------------------------------------------------------------- BuocEpKieu: cau hinh
def test_buoc_ep_kieu_tat_ca_cot_va_repr():
    """Thuoc tinh tat_ca_cot va repr hoat dong dung."""
    buoc = BuocEpKieu(cot_so_nguyen=["a"], cot_gio=["b"])
    assert buoc.tat_ca_cot == ["a", "b"]
    chuoi = repr(buoc)
    assert "BuocEpKieu" in chuoi
    assert "['a']" in chuoi
