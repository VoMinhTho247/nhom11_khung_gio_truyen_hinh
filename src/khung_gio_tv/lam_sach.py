"""Cac buoc lam sach du lieu: lop truu tuong va cac lop con, moi lop con xu ly mot khuyet tat."""

from abc import ABC, abstractmethod

import pandas as pd

from khung_gio_tv.lop_co_so import LoiCauHinh, ThieuCotError

class BuocLamSach(ABC):
    """Giao dien chung: mot buoc lam sach nhan mot bang va tra ve mot bang moi."""

    @abstractmethod
    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ap dung buoc lam sach len bang du lieu.

        Tham so:
            df: bang du lieu dau vao; khong duoc sua truc tiep.

        Tra ve:
            Bang moi da qua buoc lam sach.

        Ngoai le:
            ThieuCotError: khi bang thieu mot cot ma buoc nay can.
        """

    def __repr__(self) -> str:
        """Ten lop, dung khi ghi nhat ky."""
        return f"{type(self).__name__}()"


class BuocBoTrung(BuocLamSach):
    """Bo cac ban ghi trung theo cot dinh danh; dong thieu khoa khong bi coi la trung."""

    CACH_GIU_HOP_LE = ("first", "last")

    def __init__(self, khoa_dinh_danh: list[str], giu: str = "first") -> None:
        """Khoi tao buoc bo trung.

        Tham so:
            khoa_dinh_danh: cac cot cung xac dinh mot ban ghi (vi du ["ma_imdb"]).
            giu: giu ban ghi dau tien ("first") hay cuoi cung ("last") trong nhom trung.

        Ngoai le:
            LoiCauHinh: khi khoa_dinh_danh rong hoac giu khong hop le.
        """
        if not khoa_dinh_danh:
            raise LoiCauHinh("khoa_dinh_danh khong duoc rong")
        if giu not in self.CACH_GIU_HOP_LE:
            raise LoiCauHinh(f"giu phai la mot trong {self.CACH_GIU_HOP_LE}, nhan duoc {giu!r}")
        self._khoa_dinh_danh = list(khoa_dinh_danh)
        self._giu = giu

    @property
    def khoa_dinh_danh(self) -> list[str]:
        """Danh sach cot dinh danh (ban sao, sua ben ngoai khong anh huong buoc nay)."""
        return list(self._khoa_dinh_danh)

    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bo ban ghi trung theo cac cot dinh danh.

        Tham so:
            df: bang du lieu can bo trung.

        Tra ve:
            Bang moi, chi giu mot ban ghi trong moi nhom trung; dong co khoa thieu
            duoc giu nguyen. Chi so dong duoc danh lai tu 0.

        Ngoai le:
            ThieuCotError: khi mot cot dinh danh khong co trong df.
        """
        cot_thieu = [c for c in self._khoa_dinh_danh if c not in df.columns]
        if cot_thieu:
            raise ThieuCotError(f"{type(self).__name__} thieu cot bat buoc: {cot_thieu}")
        co_du_khoa = df[self._khoa_dinh_danh].notna().all(axis=1)
        la_ban_sao = df.duplicated(subset=self._khoa_dinh_danh, keep=self._giu)
        return df[~(la_ban_sao & co_du_khoa)].reset_index(drop=True)

    def __repr__(self) -> str:
        """Ten lop kem cau hinh, dung khi ghi nhat ky."""
        return f"BuocBoTrung(khoa_dinh_danh={self._khoa_dinh_danh!r}, giu={self._giu!r})"
