"""Phan tich khung ngay-gio phat song: tinh muc vuot troi cua diem so."""

import numpy as np
import pandas as pd


class ChiSoVuotTroi:
    """Tinh muc vuot troi tho, vuot troi dieu chinh va ty le con lai."""

    def __init__(self, cot_doi_chieu: list[str], nguong_nhom_nho: int = 5) -> None:
        """Khoi tao bo tinh chi so.

        Mo ta: Luu cac cot dung de lap nhom doi chieu va nguong nhom nho.
        Tham so:
            cot_doi_chieu: danh sach cot lap nhom, vd ["the_loai_chinh", "loai_mang"].
            nguong_nhom_nho: nhom co it phim hon nguong nay thi dung moc chung.
        Tra ve: None.
        Ngoai le: khong co.
        """
        self.cot_doi_chieu = cot_doi_chieu
        self.nguong_nhom_nho = nguong_nhom_nho

    @staticmethod
    def trung_vi(mang: pd.Series) -> float:
        """Tinh trung vi bang NumPy, bo qua gia tri thieu.

        Mo ta: Bo NaN roi tinh trung vi cua day gia tri.
        Tham so:
            mang: Series chua cac gia tri so.
        Tra ve: trung vi (float), hoac NaN neu khong con gia tri nao.
        Ngoai le: khong co.
        """
        sach = mang.dropna().to_numpy()
        return float(np.median(sach)) if len(sach) > 0 else float("nan")

    def tinh_phan_du_dieu_chinh(self, df: pd.DataFrame, cot_gia_tri: str) -> pd.Series:
        """Tinh chenh lech cua tung phim so voi trung vi nhom doi chieu cua no.

        Mo ta: Voi moi phim, lay diem cua phim tru di trung vi cua nhom
            (cung the loai, cung loai mang). Nhom qua nho thi dung moc chung.
        Tham so:
            df: bang du lieu da loc.
            cot_gia_tri: ten cot can tinh, vd "diem_imdb".
        Tra ve: Series cung chi muc voi df, la phan du cua tung dong.
        Ngoai le: KeyError neu thieu cot (se doi sang ThieuCotError sau).
        """
        moc_chung = self.trung_vi(df[cot_gia_tri])
        nhom = df.groupby(self.cot_doi_chieu)[cot_gia_tri]
        trung_vi_nhom = nhom.transform(self.trung_vi)
        so_phim_nhom = nhom.transform("count")

        # Nhom qua it phim thi nhieu, dung moc chung thay the
        chuan_ap_dung = np.where(
            so_phim_nhom >= self.nguong_nhom_nho, trung_vi_nhom, moc_chung
        )
        return df[cot_gia_tri] - chuan_ap_dung