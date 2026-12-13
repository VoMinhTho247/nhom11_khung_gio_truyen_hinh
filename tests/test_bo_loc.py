import pandas as pd

from khung_gio_tv.phan_tich import BoLocPhamVi


def test_bo_loc_pham_vi_giu_dung_series():
    bang = pd.DataFrame({
        "ma_tvmaze": [1, 2],
        "quoc_gia_mang": ["United States", "United Kingdom"],
        "loai_show": "Scripted",
        "ngay_cong_chieu": pd.Timestamp("2015-01-01"),
        "diem_imdb": 8.0,
        "so_phieu": 1000,
        "gio_phat": "21:00",
        "cac_ngay_phat": [["Sunday"], ["Sunday"]],
        "loai_mang": "Cable",
    })
    da_loc, nhat_ky = BoLocPhamVi().loc(bang)
    assert da_loc["ma_tvmaze"].tolist() == [1]
    assert nhat_ky["ban_dau"] == 2
    assert nhat_ky["mang_dung_quoc_gia"] == 1
