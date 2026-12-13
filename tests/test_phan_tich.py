import pandas as pd
import pytest

from khung_gio_tv.cau_hinh import CauHinh
from khung_gio_tv.lop_co_so import ThieuCotError
from khung_gio_tv.phan_tich import ChiSoVuotTroi, loc_pham_vi, trung_vi_co_trong_so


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
