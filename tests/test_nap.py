"""Kiem thu cho nap.py (va cac lop dung chung o lop_co_so.py, cau_hinh.py).

Du lieu mau nam trong tests/du_lieu_mau/, so lieu mong doi duoc tinh tay tu cac tep do:
  - TVmaze: 6 show (5 o trang 0, 1 o trang 1); co ma IMDb: 4 (Alpha, Beta, Gamma, Epsilon).
  - title.basics: 6 dong, giu lai 3 (tt1 tvSeries, tt2 tvMiniSeries, tt5 tvSeries), loai 3.
  - title.ratings: 4 dong (tt1, tt2, tt3, tt5).
  - Khop co_ban: Alpha, Beta (Gamma la movie, Epsilon khong co) = 2. Khop diem: Alpha, Beta, Gamma = 3.
  - Khop loai mang: ABC (Alpha, Zeta), STARZ~Starz (Beta), NBC (Delta) = 4.
"""
import gzip
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khung_gio_tv.cau_hinh import CauHinh  # noqa: E402
from khung_gio_tv.lop_co_so import (KetQuaGiaiDoan, LoiCauHinh, LoiDuLieu,  # noqa: E402
                                    LoiGhepBang, LoiNguon, ThieuCotError)
from khung_gio_tv.nap import (BoGhepBang, BoNapCoBanImdb, BoNapDiemImdb,  # noqa: E402
                              BoNapDuLieu, BoNapLoaiMang, BoNapTvmaze, nap_du_lieu)

MAU = Path(__file__).resolve().parent / "du_lieu_mau"
TVMAZE = MAU / "tvmaze_mau"
CO_BAN = MAU / "title.basics_mau.tsv"
DIEM = MAU / "title.ratings_mau.tsv"
LOAI_MANG = MAU / "loai_mang_mau.csv"
CAU_HINH_YAML = Path(__file__).resolve().parents[1] / "cau_hinh.yaml"


# ---------------------------------------------------------------- nap_du_lieu: truong hop thuong
def test_nap_du_lieu_thu_muc_tvmaze():
    bang = nap_du_lieu(TVMAZE)
    assert len(bang) == 6                       # 5 show o trang 0 + 1 show o trang 1
    assert list(bang["ten_tvmaze"]) == ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    assert {"ma_imdb", "gio_phat", "cac_ngay_phat", "ten_mang"} <= set(bang.columns)


def test_nap_du_lieu_tep_diem():
    bang = nap_du_lieu(DIEM)
    assert list(bang.columns) == ["ma_imdb", "diem_imdb", "so_phieu"]
    assert len(bang) == 4
    assert bang.loc[bang["ma_imdb"] == "tt0000001", "diem_imdb"].iloc[0] == 8.0


def test_nap_du_lieu_co_ban_loc_loai_va_dau_nhay():
    bang = nap_du_lieu(CO_BAN)
    assert sorted(bang["ma_imdb"]) == ["tt0000001", "tt0000002", "tt0000005"]
    assert set(bang["loai_tieu_de"]) == {"tvSeries", "tvMiniSeries"}
    # tieu de co dau nhay le van doc dung, khong lam hong dong
    assert '"Quoted Title' in set(bang["ten_imdb"])
    # \N tro thanh gia tri thieu that
    assert bang.loc[bang["ma_imdb"] == "tt0000005", "thoi_luong_imdb"].isna().all()


def test_nap_du_lieu_tep_tsv_nen_gz(tmp_path):
    tep_gz = tmp_path / "title.ratings.tsv.gz"
    with open(DIEM, "rb") as nguon, gzip.open(tep_gz, "wb") as dich:
        shutil.copyfileobj(nguon, dich)
    assert len(nap_du_lieu(tep_gz)) == 4


def test_nap_du_lieu_bang_tra_loai_mang():
    bang = nap_du_lieu(LOAI_MANG)
    assert list(bang["ten_mang"]) == ["ABC", "NBC", "Starz"]


# ---------------------------------------------------------------- nap_du_lieu: ca bien
def test_nap_du_lieu_tep_khong_ton_tai():
    with pytest.raises(LoiNguon):
        nap_du_lieu(MAU / "khong_co_tep.tsv")


def test_nap_du_lieu_bang_rong_json(tmp_path):
    tep = tmp_path / "rong.json"
    tep.write_text("[]", encoding="utf-8")
    with pytest.raises(ThieuCotError):          # khong co show nao thi cung khong co cot nao
        nap_du_lieu(tep)


def test_nap_du_lieu_tsv_chi_co_tieu_de(tmp_path):
    tep = tmp_path / "title.ratings.tsv"
    tep.write_text("tconst\taverageRating\tnumVotes\n", encoding="utf-8")
    bang = nap_du_lieu(tep)
    assert len(bang) == 0 and list(bang.columns) == ["ma_imdb", "diem_imdb", "so_phieu"]


def test_nap_du_lieu_thieu_cot_bat_buoc(tmp_path):
    tep = tmp_path / "title.ratings.tsv"
    tep.write_text("tconst\taverageRating\nttx\t5.0\n", encoding="utf-8")
    with pytest.raises(ThieuCotError, match="numVotes"):
        BoNapDiemImdb(tep).doc()


def test_nap_du_lieu_cot_toan_gia_tri_thieu(tmp_path):
    tep = tmp_path / "title.ratings.tsv"
    tep.write_text("tconst\taverageRating\tnumVotes\ntt1\t\\N\t5\ntt2\t\\N\t6\n", encoding="utf-8")
    bang = nap_du_lieu(tep)
    assert bang["diem_imdb"].isna().all() and len(bang) == 2


def test_nap_du_lieu_dinh_dang_la(tmp_path):
    tep = tmp_path / "du_lieu.txt"
    tep.write_text("abc", encoding="utf-8")
    with pytest.raises(LoiNguon):
        nap_du_lieu(tep)


def test_nap_du_lieu_json_hong(tmp_path):
    tep = tmp_path / "hong.json"
    tep.write_text("{khong phai json", encoding="utf-8")
    with pytest.raises(LoiNguon):
        nap_du_lieu(tep)


# ---------------------------------------------------------------- BoGhepBang
def _tao_bo_ghep(bo_loai_mang=None):
    return BoGhepBang(BoNapTvmaze(TVMAZE), BoNapCoBanImdb(CO_BAN), BoNapDiemImdb(DIEM),
                      bo_loai_mang)


def test_ghep_bang_thong_ke_tinh_tay():
    bo_ghep = _tao_bo_ghep(BoNapLoaiMang(LOAI_MANG))
    bang = bo_ghep.ghep()
    assert bo_ghep.thong_ke == {
        "series_tvmaze": 6, "co_ma_imdb": 4, "khop_co_ban": 2, "khop_diem": 3,
        "dong_sau_ghep": 6, "khop_loai_mang": 4}
    assert len(bang) == len(bo_ghep) == 6      # ghep trai: khong mat va khong nhan doi dong


def test_ghep_bang_ten_mang_khong_phan_biet_hoa_thuong():
    bang = _tao_bo_ghep(BoNapLoaiMang(LOAI_MANG)).ghep()
    # tep tra ghi "Starz", du lieu TVmaze ghi "STARZ"
    assert bang.loc[bang["ten_tvmaze"] == "Beta", "loai_mang"].iloc[0] == "Cable"
    assert "_khoa_mang" not in bang.columns


def test_ghep_bang_khoa_trung_o_bang_phai(tmp_path):
    tep = tmp_path / "title.ratings.tsv"
    tep.write_text("tconst\taverageRating\tnumVotes\ntt0000001\t8.0\t5\ntt0000001\t9.0\t6\n",
                   encoding="utf-8")
    bo_ghep = BoGhepBang(BoNapTvmaze(TVMAZE), BoNapCoBanImdb(CO_BAN), BoNapDiemImdb(tep))
    with pytest.raises(LoiGhepBang):
        bo_ghep.ghep()


# ---------------------------------------------------------------- lop co so
def test_bo_nap_du_lieu_la_lop_truu_tuong():
    with pytest.raises(TypeError):
        BoNapDuLieu("bat_ky")


def test_bo_nap_co_ban_ghi_ket_qua_giai_doan():
    bo_nap = BoNapCoBanImdb(CO_BAN)
    bo_nap.doc()
    assert bo_nap.ket_qua.so_dong_vao == 6
    assert bo_nap.ket_qua.so_dong_ra == 3
    assert bo_nap.ket_qua.so_dong_bi_loai == 3
    assert bo_nap.ket_qua.ly_do_loai == {"khong_thuoc_loai_giu": 3}


def test_ket_qua_giai_doan_so_dong_bi_loai_va_repr():
    ket_qua = KetQuaGiaiDoan("thu", 100, 60, {"loi": 40})
    assert ket_qua.so_dong_bi_loai == 40
    assert "vao=100" in repr(ket_qua) and "bi_loai=40" in repr(ket_qua)


def test_ket_qua_giai_doan_so_dong_am():
    with pytest.raises(LoiDuLieu):
        KetQuaGiaiDoan("thu", -1, 0)


def test_cay_ngoai_le():
    assert issubclass(LoiNguon, LoiDuLieu) and issubclass(ThieuCotError, LoiDuLieu)
    assert issubclass(LoiGhepBang, LoiDuLieu) and issubclass(LoiCauHinh, Exception)


# ---------------------------------------------------------------- CauHinh
def test_cau_hinh_doc_tep_thuong():
    cau_hinh = CauHinh.tu_tep(CAU_HINH_YAML)
    assert cau_hinh.dpi >= 150 and cau_hinh.seed == 42
    assert cau_hinh.pham_vi_nam[0] <= cau_hinh.pham_vi_nam[1]
    assert cau_hinh.doi_ten_cot["tvmaze"]["externals.imdb"] == "ma_imdb"
    assert cau_hinh.duong_dan("tvmaze").as_posix() == "data/raw/tvmaze"


def test_cau_hinh_thieu_khoa(tmp_path):
    du_lieu = yaml.safe_load(CAU_HINH_YAML.read_text(encoding="utf-8"))
    del du_lieu["ngau_nhien"]["seed"]
    tep = tmp_path / "hong.yaml"
    tep.write_text(yaml.safe_dump(du_lieu), encoding="utf-8")
    with pytest.raises(LoiCauHinh, match="ngau_nhien.seed"):
        CauHinh.tu_tep(tep)


def test_cau_hinh_duong_dan_tuyet_doi(tmp_path):
    du_lieu = yaml.safe_load(CAU_HINH_YAML.read_text(encoding="utf-8"))
    du_lieu["duong_dan"]["tvmaze"] = "C:/Users/x/tvmaze"
    tep = tmp_path / "sai.yaml"
    tep.write_text(yaml.safe_dump(du_lieu), encoding="utf-8")
    with pytest.raises(LoiCauHinh):
        CauHinh.tu_tep(tep)


def test_cau_hinh_tham_so_phan_tich():
    cau_hinh = CauHinh.tu_tep(CAU_HINH_YAML)
    tham_so = cau_hinh.cau_hinh_phan_tich
    assert tham_so["pham_vi_nam"] == (2000, 2025)
    assert tham_so["do_rong_nhom_gio"] == 1
    assert tham_so["so_show_toi_thieu"] >= 1 and tham_so["nguong_nhom_nho"] >= 1
    assert cau_hinh.so_khung_hien_thi >= 1


def test_cau_hinh_mac_dinh_va_muc():
    cau_hinh = CauHinh.mac_dinh()
    muc = cau_hinh.muc("lam_sach")
    muc.clear()  # sua ban sao khong duoc anh huong cau hinh
    assert cau_hinh.muc("lam_sach")
    with pytest.raises(LoiCauHinh, match="khong_co"):
        cau_hinh.muc("khong_co")


@pytest.mark.parametrize("khoa, gia_tri", [("do_rong_nhom_gio", 0), ("do_rong_nhom_gio", 25),
                                          ("so_show_toi_thieu", 0), ("nguong_nhom_nho", "5")])
def test_cau_hinh_phan_tich_sai_gia_tri(tmp_path, khoa, gia_tri):
    du_lieu = yaml.safe_load(CAU_HINH_YAML.read_text(encoding="utf-8"))
    du_lieu["phan_tich"][khoa] = gia_tri
    tep = tmp_path / "sai.yaml"
    tep.write_text(yaml.safe_dump(du_lieu), encoding="utf-8")
    with pytest.raises(LoiCauHinh, match=khoa):
        CauHinh.tu_tep(tep)


def test_cau_hinh_thieu_khoa_phan_tich(tmp_path):
    du_lieu = yaml.safe_load(CAU_HINH_YAML.read_text(encoding="utf-8"))
    del du_lieu["phan_tich"]["so_show_toi_thieu"]
    tep = tmp_path / "hong.yaml"
    tep.write_text(yaml.safe_dump(du_lieu), encoding="utf-8")
    with pytest.raises(LoiCauHinh, match="so_show_toi_thieu"):
        CauHinh.tu_tep(tep)
