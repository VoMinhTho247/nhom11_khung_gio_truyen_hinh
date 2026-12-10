import pandas as pd
import pytest

from khung_gio_tv.phan_tich import ChiSoVuotTroi


def test_phan_du_dieu_chinh_tinh_tay():
    df = pd.DataFrame({
        "the_loai_chinh": ["Drama", "Drama", "Comedy", "Comedy", "Crime"],
        "loai_mang": ["cable", "cable", "broadcast", "broadcast", "cable"],
        "diem_imdb": [8.0, 8.4, 6.0, 6.4, 9.0],
    })
    cs = ChiSoVuotTroi(["the_loai_chinh", "loai_mang"], nguong_nhom_nho=2)
    ket_qua = cs.tinh_phan_du_dieu_chinh(df, "diem_imdb")
    assert list(ket_qua) == pytest.approx([-0.2, 0.2, -0.2, 0.2, 1.0])