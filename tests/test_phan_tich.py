import pandas as pd
import pytest

from khung_gio_tv.cau_hinh import CauHinh
from khung_gio_tv.lop_co_so import ThieuCotError
from khung_gio_tv.phan_tich import (ChiSoVuotTroi, _them_khung_gio, loc_pham_vi, tao_cac_bang,
                                    tinh_phan_du_theo_the_loai, tong_hop, tra_loi_cau_hoi,
                                    trung_vi_co_trong_so)


def test_phan_du_dieu_chinh_tinh_tay():
    df = pd.DataFrame({
        "the_loai_chinh": ["Drama", "Drama", "Comedy", "Comedy", "Crime"],
        "loai_mang": ["cable", "cable", "broadcast", "broadcast", "cable"],
        "diem_imdb": [8.0, 8.4, 6.0, 6.4, 9.0],
    })
    cs = ChiSoVuotTroi(["the_loai_chinh", "loai_mang"], nguong_nhom_nho=2)
    ket_qua = cs.tinh_phan_du_dieu_chinh(df, "diem_imdb")
    assert list(ket_qua) == pytest.approx([-0.2, 0.2, -0.2, 0.2, 1.0])


def _tao_bang_mau() -> pd.DataFrame:
    """30 series: 15 Drama/Cable diem 8.0 phat Chu nhat 22h, 15 Comedy/Broadcast diem 6.0
    phat thu Hai 20h. Them 3 dong phai bi loc (sai nuoc, sai loai, thieu diem)."""
    dong = []
    for i in range(30):
        a = i < 15
        dong.append({
            "ma_tvmaze": i, "quoc_gia_mang": "United States", "loai_show": "Scripted",
            "ngay_cong_chieu": pd.Timestamp("2010-05-01"), "diem_imdb": 8.0 if a else 6.0,
            "so_phieu": 1000, "gio_phat": "22:00" if a else "20:00",
            "cac_ngay_phat": ["Sunday"] if a else ["Monday"],
            "loai_mang": "Cable" if a else "Broadcast",
            "the_loai_tvmaze": ["Drama"] if a else ["Comedy"], "the_loai_imdb": None})
    bang = pd.DataFrame(dong)
    sai = bang.iloc[:3].copy()
    sai["ma_tvmaze"] = [100, 101, 102]
    sai["quoc_gia_mang"] = ["Canada", "United States", "United States"]
    sai["loai_show"] = ["Scripted", "Reality", "Scripted"]
    sai["diem_imdb"] = [8.0, 8.0, None]
    return pd.concat([bang, sai], ignore_index=True)


def test_trung_vi_co_trong_so_tinh_tay():
    assert trung_vi_co_trong_so([7, 8, 9], [1, 0.5, 0.5]) == pytest.approx(7.5)
    assert trung_vi_co_trong_so([7, 8, 9], [0.5, 1 / 3, 1 / 3]) == pytest.approx(8.0)


def test_trung_vi_co_trong_so_bien():
    assert pd.isna(trung_vi_co_trong_so([], []))
    with pytest.raises(ValueError):
        trung_vi_co_trong_so([1, 2], [1])


def test_loc_pham_vi_nhat_ky_tinh_tay():
    da_loc, nhat_ky = loc_pham_vi(_tao_bang_mau(), CauHinh.mac_dinh())
    assert len(da_loc) == 30
    assert nhat_ky["ban_dau"] == 33 and nhat_ky["mang_dung_quoc_gia"] == 32
    assert nhat_ky["dung_loai_show"] == 31 and nhat_ky["co_diem_imdb"] == 30


def test_loc_pham_vi_thieu_cot():
    with pytest.raises(ThieuCotError):
        loc_pham_vi(_tao_bang_mau().drop(columns="loai_mang"), CauHinh.mac_dinh())


def test_tong_hop_tinh_tay():
    df = pd.DataFrame({"loai_mang": ["A", "A", "B"], "diem_imdb": [6.0, 8.0, 7.0],
                       "so_phieu": [100, 300, 50]})
    bang = tong_hop(df, ["loai_mang"]).set_index("loai_mang")
    assert bang.loc["A", "so_series"] == 2 and bang.loc["A", "diem_trung_vi"] == 7.0
    assert bang.loc["A", "so_phieu_trung_vi"] == 200


def test_tong_hop_bien():
    df = pd.DataFrame({"loai_mang": ["A"], "diem_imdb": [None], "so_phieu": [None]})
    assert pd.isna(tong_hop(df, ["loai_mang"]).loc[0, "diem_trung_vi"])
    assert tong_hop(df.iloc[0:0], ["loai_mang"]).empty
    with pytest.raises(ThieuCotError):
        tong_hop(df, ["khong_co"])


def test_tao_cac_bang_vuot_troi_tinh_tay():
    bang = tao_cac_bang(_tao_bang_mau(), CauHinh.mac_dinh())
    vt = bang["vuot_troi_theo_khung"]
    diem = vt[vt["chi_so"] == "diem_imdb"].set_index("thu")
    assert diem.loc["Sunday", "vuot_troi_tho"] == pytest.approx(1.0)
    assert diem.loc["Sunday", "vuot_troi_dieu_chinh"] == pytest.approx(0.0)
    assert diem.loc["Sunday", "ty_le_con_lai_pct"] == pytest.approx(0.0)
    assert diem.loc["Monday", "vuot_troi_tho"] == pytest.approx(-1.0)
    assert pd.isna(diem.loc["Monday", "ty_le_con_lai_pct"])
    assert set(bang) >= {"thong_ke_theo_khung", "thong_ke_theo_loai_mang",
                         "thong_ke_theo_the_loai", "vuot_troi_theo_khung"}


def test_tra_loi_cau_hoi_khoa_va_bang_khong_bi_sua():
    df = _tao_bang_mau()
    truoc = df.copy(deep=True)
    ket_qua = tra_loi_cau_hoi(df, CauHinh.mac_dinh())
    assert ket_qua["so_series_phan_tich"] == 30 and ket_qua["so_khung_du_dieu_kien"] == 2
    assert ket_qua["khung_diem_tot_nhat"]["thu"] in ("Sunday", "Monday")
    assert ket_qua["moc_chung_diem"] == pytest.approx(7.0)
    pd.testing.assert_frame_equal(df, truoc)


def test_tra_loi_cau_hoi_khong_khung_nao_du_series():
    ket_qua = tra_loi_cau_hoi(_tao_bang_mau().iloc[[0, 1, 20, 21]], CauHinh.mac_dinh())
    assert ket_qua["khung_diem_tot_nhat"] is None and ket_qua["so_khung_du_dieu_kien"] == 0


def test_them_khung_gio_tinh_tay():
    """Series 1 phat 21:30 Chu nhat va thu Hai, series 2 phat 22:00 Chu nhat."""
    df = pd.DataFrame({"ma_tvmaze": [1, 2], "gio_phat": ["21:30", "22:00"],
                       "cac_ngay_phat": [["Sunday", "Monday"], ["Sunday"]]})
    khung = _them_khung_gio(df, do_rong=1)
    cap = set(zip(khung["ma_tvmaze"], khung["thu"], khung["nhom_gio"]))
    assert cap == {(1, "Sunday", 21), (1, "Monday", 21), (2, "Sunday", 22)}


def test_them_khung_gio_nhom_hai_gio_va_bo_trung():
    """Nhom rong 2 gio: 21:30 vao nhom 20, 22:00 vao nhom 22; ngay lap chi tinh mot lan."""
    df = pd.DataFrame({"ma_tvmaze": [1, 2], "gio_phat": ["21:30", "22:00"],
                       "cac_ngay_phat": [["Sunday", "Sunday"], ["Sunday"]]})
    khung = _them_khung_gio(df, do_rong=2)
    assert len(khung) == 2
    assert dict(zip(khung["ma_tvmaze"], khung["nhom_gio"])) == {1: 20, 2: 22}


def _series_mau(loai_mang, the_loai, diem):
    return pd.DataFrame({"ma_tvmaze": range(1, len(diem) + 1), "loai_mang": loai_mang,
                         "the_loai_tvmaze": the_loai, "the_loai_imdb": None,
                         "diem_imdb": diem})


def test_phan_du_theo_the_loai_nhom_du_lon_tinh_tay():
    """4 series Drama/Cable diem 7, 8, 9, 10: trung vi nhom 8.5, phan du -1.5, -0.5, 0.5, 1.5."""
    series = _series_mau(["Cable"] * 4, [["Drama"]] * 4, [7.0, 8.0, 9.0, 10.0])
    phan_du = tinh_phan_du_theo_the_loai(series, "diem_imdb", nguong_nhom_nho=2)
    assert list(phan_du) == pytest.approx([-1.5, -0.5, 0.5, 1.5])
    assert list(phan_du.index) == [1, 2, 3, 4]


def test_phan_du_theo_the_loai_nhom_nho_lui_ve_loai_mang():
    """Drama/Cable co 2 series (7, 9) -> trung vi 8. Comedy/Cable chi co 1 series (5) < nguong 2
    nen lui ve trung vi loai mang Cable = trung vi(7, 9, 5) = 7, phan du = 5 - 7 = -2."""
    series = _series_mau(["Cable"] * 3, [["Drama"], ["Drama"], ["Comedy"]], [7.0, 9.0, 5.0])
    phan_du = tinh_phan_du_theo_the_loai(series, "diem_imdb", nguong_nhom_nho=2)
    assert list(phan_du) == pytest.approx([-1.0, 1.0, -2.0])
