"""Cac buoc lam sach du lieu: lop truu tuong va cac lop con, moi lop con xu ly mot khuyet tat."""

from abc import ABC, abstractmethod

import re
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

    
class BuocEpKieu(BuocLamSach):
    """Chuyen dung kieu du lieu cho cac cot so, ngay va kiem tra dinh dang gio HH:MM."""

    MAU_GIO_HOP_LE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

    def __init__(
        self,
        cot_so_nguyen: list[str] | None = None,
        cot_so_thuc: list[str] | None = None,
        cot_ngay: list[str] | None = None,
        cot_gio: list[str] | None = None,
    ) -> None:
        """Khoi tao buoc ep kieu voi danh sach cot theo tung nhom kieu.

        Tham so:
            cot_so_nguyen: cac cot ep sang kieu so nguyen cho phep thieu (Int64).
            cot_so_thuc: cac cot ep sang kieu so thuc (float64).
            cot_ngay: cac cot ep sang kieu ngay gio (datetime64[ns]).
            cot_gio: cac cot gio phat song can kiem tra dinh dang HH:MM (00:00 - 23:59).
        """
        self._cot_so_nguyen = list(cot_so_nguyen or [])
        self._cot_so_thuc = list(cot_so_thuc or [])
        self._cot_ngay = list(cot_ngay or [])
        self._cot_gio = list(cot_gio or [])
        self.so_o_loi_kieu: dict[str, int] = {}

    @property
    def tat_ca_cot(self) -> list[str]:
        """Danh sach toan bo cac cot duoc cau hinh ep kieu."""
        return (
            self._cot_so_nguyen
            + self._cot_so_thuc
            + self._cot_ngay
            + self._cot_gio
        )

    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ap dung ep kieu len bang du lieu; gia tri khong hop le chuyen thanh NaN/NaT.

        Tham so:
            df: bang du lieu dau vao.

        Tra ve:
            Bang moi voi cac cot da duoc ep dung kieu.

        Ngoai le:
            ThieuCotError: khi bang thieu cot da khai bao trong cau hinh ep kieu.
        """
        cot_thieu = [c for c in self.tat_ca_cot if c not in df.columns]
        if cot_thieu:
            raise ThieuCotError(f"{type(self).__name__} thieu cot bat buoc: {cot_thieu}")

        ket_qua = df.copy()
        self.so_o_loi_kieu = {}

        for cot in self._cot_so_nguyen:
            truoc_thieu = int(ket_qua[cot].isna().sum())
            so = pd.to_numeric(ket_qua[cot], errors="coerce")
            # Gia tri le thap phan (vd 8.5) khong hop le voi so nguyen -> chuyen thanh NA
            la_so_le = so.notna() & (so % 1 != 0)
            so = so.mask(la_so_le)
            ket_qua[cot] = so.astype("Int64")
            self.so_o_loi_kieu[cot] = int(ket_qua[cot].isna().sum()) - truoc_thieu

        for cot in self._cot_so_thuc:
            truoc_thieu = int(ket_qua[cot].isna().sum())
            ket_qua[cot] = pd.to_numeric(ket_qua[cot], errors="coerce").astype("float64")
            self.so_o_loi_kieu[cot] = int(ket_qua[cot].isna().sum()) - truoc_thieu

        for cot in self._cot_ngay:
            truoc_thieu = int(ket_qua[cot].isna().sum())
            ket_qua[cot] = pd.to_datetime(ket_qua[cot], errors="coerce")
            self.so_o_loi_kieu[cot] = int(ket_qua[cot].isna().sum()) - truoc_thieu

        for cot in self._cot_gio:
            truoc_thieu = int(ket_qua[cot].isna().sum())
            chuoi = ket_qua[cot].astype("string").str.strip()
            hop_le = chuoi.str.match(self.MAU_GIO_HOP_LE, na=False)
            ket_qua[cot] = chuoi.where(hop_le, other=pd.NA)
            self.so_o_loi_kieu[cot] = int(ket_qua[cot].isna().sum()) - truoc_thieu

        return ket_qua

    def __repr__(self) -> str:
        """Ten lop kem cau hinh cac nhom cot ep kieu."""
        return (
            f"BuocEpKieu(cot_so_nguyen={self._cot_so_nguyen!r}, "
            f"cot_so_thuc={self._cot_so_thuc!r}, "
            f"cot_ngay={self._cot_ngay!r}, "
            f"cot_gio={self._cot_gio!r})"
        )