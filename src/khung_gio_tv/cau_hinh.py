"""Doc cau_hinh.yaml, kiem tra gia tri va cap cho cac lop khac."""
from pathlib import Path, PurePosixPath, PureWindowsPath

import yaml

from .lop_co_so import LoiCauHinh

MUC_NHAT_KY_HOP_LE = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
DPI_TOI_THIEU = 150

# Cac khoa duong_dan bat buoc phai co trong cau_hinh.yaml.
KHOA_DUONG_DAN = (
    "tvmaze", "imdb_co_ban", "imdb_diem", "loai_mang", "thu_muc_trung_gian",
    "thu_muc_da_xu_ly", "thu_muc_bang", "thu_muc_hinh", "tom_tat", "nhat_ky",
)


class CauHinh:
    """Giu cau hinh da kiem tra. Tao bang CauHinh.tu_tep(...), dung qua cac thuoc tinh."""

    def __init__(self, du_lieu: dict):
        self._du_lieu = du_lieu
        self._kiem_tra()

    @classmethod
    def tu_tep(cls, duong_dan="cau_hinh.yaml") -> "CauHinh":
        """Doc tep yaml. Bao LoiCauHinh neu tep khong co, sai cu phap hoac sai gia tri."""
        tep = Path(duong_dan)
        if not tep.is_file():
            raise LoiCauHinh(f"Khong tim thay tep cau hinh: {tep}")
        try:
            du_lieu = yaml.safe_load(tep.read_text(encoding="utf-8"))
        except yaml.YAMLError as loi:
            raise LoiCauHinh(f"{tep}: sai cu phap yaml ({loi})") from loi
        if not isinstance(du_lieu, dict):
            raise LoiCauHinh(f"{tep}: noi dung phai la cac muc 'khoa: gia tri'")
        return cls(du_lieu)

    # ---------------------------------------------------------------- lay gia tri
    def _lay(self, *khoa):
        """Lay mot gia tri long nhau, bao LoiCauHinh ghi ro khoa nao thieu."""
        hien_tai = self._du_lieu
        for ten in khoa:
            if not isinstance(hien_tai, dict) or ten not in hien_tai:
                raise LoiCauHinh(f"cau_hinh.yaml thieu khoa: {'.'.join(khoa)}")
            hien_tai = hien_tai[ten]
        return hien_tai

    def duong_dan(self, ten: str) -> Path:
        """Duong dan tuong doi (tu thu muc goc kho) cua mot muc trong 'duong_dan'."""
        return Path(self._lay("duong_dan", ten))

    # ---------------------------------------------------------------- thuoc tinh
    @property
    def seed(self) -> int:
        return self._lay("ngau_nhien", "seed")

    @property
    def nguong_so_phieu(self) -> int:
        return self._lay("phan_tich", "nguong_so_phieu")

    @property
    def loai_tieu_de(self) -> list[str]:
        return list(self._lay("nap", "loai_tieu_de"))

    @property
    def kich_thuoc_khoi(self) -> int:
        return self._lay("nap", "kich_thuoc_khoi")

    @property
    def quoc_gia_mang(self) -> str:
        return self._lay("phan_tich", "quoc_gia_mang")

    @property
    def loai_show(self) -> str:
        return self._lay("phan_tich", "loai_show")

    @property
    def dpi(self) -> int:
        return self._lay("bieu_do", "dpi")

    @property
    def muc_nhat_ky(self) -> str:
        return self._lay("nhat_ky", "muc")

    # ---------------------------------------------------------------- kiem tra
    def _kiem_tra(self) -> None:
        """Kiem tra toan bo gia tri ngay luc tao, de loi hien ra som va noi ro khoa nao sai."""
        for ten in KHOA_DUONG_DAN:
            gia_tri = self._lay("duong_dan", ten)
            if not isinstance(gia_tri, str) or not gia_tri.strip():
                raise LoiCauHinh(f"duong_dan.{ten} phai la chuoi khong rong")
            # Kiem tra theo ca quy uoc Windows va Linux, de ket qua giong nhau tren moi may.
            kieu_win, kieu_posix = PureWindowsPath(gia_tri), PurePosixPath(gia_tri)
            tuyet_doi = (kieu_win.is_absolute() or bool(kieu_win.drive)
                         or kieu_posix.is_absolute() or gia_tri.startswith(("/", "\\")))
            if tuyet_doi or ".." in kieu_win.parts or ".." in kieu_posix.parts:
                raise LoiCauHinh(
                    f"duong_dan.{ten} = {gia_tri!r}: phai la duong dan tuong doi "
                    "tinh tu thu muc goc cua kho (khong co o dia, khong co '..')")

        self._kiem_tra_so_nguyen("ngau_nhien.seed", self.seed, toi_thieu=0)
        self._kiem_tra_so_nguyen("phan_tich.nguong_so_phieu", self.nguong_so_phieu, toi_thieu=0)
        self._kiem_tra_so_nguyen("nap.kich_thuoc_khoi", self.kich_thuoc_khoi, toi_thieu=1)
        self._kiem_tra_so_nguyen("bieu_do.dpi", self.dpi, toi_thieu=DPI_TOI_THIEU)

        loai = self._lay("nap", "loai_tieu_de")
        if (not isinstance(loai, list) or not loai
                or not all(isinstance(x, str) and x.strip() for x in loai)):
            raise LoiCauHinh("nap.loai_tieu_de phai la danh sach chuoi, it nhat mot phan tu")
        for khoa in (("phan_tich", "quoc_gia_mang"), ("phan_tich", "loai_show")):
            gia_tri = self._lay(*khoa)
            if not isinstance(gia_tri, str) or not gia_tri.strip():
                raise LoiCauHinh(f"{'.'.join(khoa)} phai la chuoi khong rong")
        if self.muc_nhat_ky not in MUC_NHAT_KY_HOP_LE:
            raise LoiCauHinh(
                f"nhat_ky.muc = {self.muc_nhat_ky!r}: phai la mot trong {MUC_NHAT_KY_HOP_LE}")

    @staticmethod
    def _kiem_tra_so_nguyen(ten: str, gia_tri, toi_thieu: int) -> None:
        # bool la lop con cua int trong Python nen phai loai rieng (true khong phai so)
        if not isinstance(gia_tri, int) or isinstance(gia_tri, bool):
            raise LoiCauHinh(f"{ten} phai la so nguyen, dang la {gia_tri!r}")
        if gia_tri < toi_thieu:
            raise LoiCauHinh(f"{ten} phai tu {toi_thieu} tro len, dang la {gia_tri}")

    def __repr__(self) -> str:
        return (f"CauHinh(seed={self.seed}, nguong_so_phieu={self.nguong_so_phieu}, "
                f"loai_tieu_de={self.loai_tieu_de})")
