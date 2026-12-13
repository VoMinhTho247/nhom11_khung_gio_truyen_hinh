"""Doc cau_hinh.yaml, kiem tra gia tri va cap cho cac lop khac."""
import copy
from pathlib import Path, PurePosixPath, PureWindowsPath

import yaml

from .lop_co_so import LoiCauHinh

MUC_NHAT_KY_HOP_LE = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
DPI_TOI_THIEU = 150
TEP_CAU_HINH_MAC_DINH = Path(__file__).resolve().parents[2] / "cau_hinh.yaml"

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

    @classmethod
    def mac_dinh(cls) -> "CauHinh":
        """Doc cau_hinh.yaml o thu muc goc kho, dung cho ham cong khai chi nhan mot bang."""
        return cls.tu_tep(TEP_CAU_HINH_MAC_DINH)

    # ---------------------------------------------------------------- lay gia tri
    def _lay(self, *khoa):
        """Lay mot gia tri long nhau, bao LoiCauHinh ghi ro khoa nao thieu."""
        hien_tai = self._du_lieu
        for ten in khoa:
            if not isinstance(hien_tai, dict) or ten not in hien_tai:
                raise LoiCauHinh(f"cau_hinh.yaml thieu khoa: {'.'.join(khoa)}")
            hien_tai = hien_tai[ten]
        return hien_tai

    def muc(self, ten: str) -> dict:
        """Ban sao mot muc cap cao cua yaml (vi du 'lam_sach'), de thanh vien khac tu doc."""
        gia_tri = self._lay(ten)
        if not isinstance(gia_tri, dict):
            raise LoiCauHinh(f"cau_hinh.yaml: muc {ten} phai la cac dong 'khoa: gia tri'")
        return copy.deepcopy(gia_tri)

    def duong_dan(self, ten: str) -> Path:
        """Duong dan tuong doi (tu thu muc goc kho) cua mot muc trong 'duong_dan'."""
        return Path(self._lay("duong_dan", ten))

    # ---------------------------------------------------------------- thuoc tinh
    @property
    def nhom(self) -> str:
        return str(self._lay("du_an", "nhom"))

    @property
    def thanh_vien(self) -> list[str]:
        return [str(x) for x in self._lay("du_an", "thanh_vien")]

    @property
    def cau_hoi(self) -> str:
        return self._lay("du_an", "cau_hoi")

    @property
    def nguon_du_lieu(self) -> list[dict]:
        """Danh sach nguon theo khuon tom_tat.json: ten, loai, duong_dan (dau gach cheo xuoi)."""
        return [{"ten": m["ten"], "loai": m["loai"],
                 "duong_dan": self.duong_dan(m["khoa"]).as_posix()}
                for m in self._lay("nguon_du_lieu")]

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
    def pham_vi_nam(self) -> tuple[int, int]:
        """Khoang nam cong chieu can phan tich: (nho nhat, lon nhat). Lam sach khong cat nam."""
        nho, lon = self._lay("phan_tich", "pham_vi_nam")
        return nho, lon

    @property
    def doi_ten_cot(self) -> dict[str, dict[str, str]]:
        """Bang doi ten cot goc -> cot chuan cho tung nguon: tvmaze, imdb_co_ban, imdb_diem."""
        return {nguon: dict(bang) for nguon, bang in self._lay("doi_ten_cot").items()}

    @property
    def quoc_gia_mang(self) -> str:
        return self._lay("phan_tich", "quoc_gia_mang")

    @property
    def loai_show(self) -> str:
        return self._lay("phan_tich", "loai_show")

    @property
    def do_rong_nhom_gio(self) -> int:
        """Do rong moi nhom gio phat, tinh bang gio (1 den 24)."""
        return self._lay("phan_tich", "do_rong_nhom_gio")

    @property
    def so_show_toi_thieu(self) -> int:
        """So series toi thieu de mot khung (thu, nhom_gio) duoc ket luan."""
        return self._lay("phan_tich", "so_show_toi_thieu")

    @property
    def nguong_nhom_nho(self) -> int:
        """Nhom (the loai x loai mang) it hon so nay thi lui ve muc tong quat hon."""
        return self._lay("phan_tich", "nguong_nhom_nho")

    @property
    def so_khung_hien_thi(self) -> int:
        """So khung gio hien thi tren cac bieu do xep hang."""
        return self._lay("bieu_do", "so_khung_hien_thi")

    @property
    def cau_hinh_phan_tich(self) -> dict:
        """Cac tham so phan tich da kiem tra, de phan_tich.py dung thay vi tu doc yaml."""
        return {
            "quoc_gia_mang": self.quoc_gia_mang,
            "loai_show": self.loai_show,
            "pham_vi_nam": self.pham_vi_nam,
            "do_rong_nhom_gio": self.do_rong_nhom_gio,
            "so_show_toi_thieu": self.so_show_toi_thieu,
            "nguong_nhom_nho": self.nguong_nhom_nho,
            "nguong_so_phieu": self.nguong_so_phieu,
            "seed": self.seed,
        }

    @property
    def lam_sach(self) -> dict:
        """Quy tac lam sach (muc lam_sach trong yaml), do lam_sach.py su dung."""
        return self.muc("lam_sach")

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

        self._kiem_tra_du_an()
        self._kiem_tra_pham_vi_nam_va_doi_ten()
        self._kiem_tra_so_nguyen("ngau_nhien.seed", self.seed, toi_thieu=0)
        self._kiem_tra_so_nguyen("phan_tich.nguong_so_phieu", self.nguong_so_phieu, toi_thieu=0)
        self._kiem_tra_so_nguyen("nap.kich_thuoc_khoi", self.kich_thuoc_khoi, toi_thieu=1)
        self._kiem_tra_so_nguyen("bieu_do.dpi", self.dpi, toi_thieu=DPI_TOI_THIEU)
        self._kiem_tra_so_nguyen("phan_tich.so_show_toi_thieu", self.so_show_toi_thieu, toi_thieu=1)
        self._kiem_tra_so_nguyen("phan_tich.nguong_nhom_nho", self.nguong_nhom_nho, toi_thieu=1)
        self._kiem_tra_so_nguyen("bieu_do.so_khung_hien_thi", self.so_khung_hien_thi, toi_thieu=1)
        self._kiem_tra_so_nguyen("phan_tich.do_rong_nhom_gio", self.do_rong_nhom_gio, toi_thieu=1)
        if self.do_rong_nhom_gio > 24:
            raise LoiCauHinh(
                f"phan_tich.do_rong_nhom_gio phai tu 1 den 24, dang la {self.do_rong_nhom_gio}")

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

    def _kiem_tra_pham_vi_nam_va_doi_ten(self) -> None:
        """Kiem tra khoang nam va ba bang doi ten cot."""
        khoang = self._lay("phan_tich", "pham_vi_nam")
        if (not isinstance(khoang, list) or len(khoang) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in khoang)
                or khoang[0] > khoang[1]):
            raise LoiCauHinh("phan_tich.pham_vi_nam phai la [nam_nho, nam_lon] voi nam_nho <= nam_lon")
        for nguon in ("tvmaze", "imdb_co_ban", "imdb_diem"):
            bang = self._lay("doi_ten_cot", nguon)
            if (not isinstance(bang, dict) or not bang
                    or not all(isinstance(k, str) and isinstance(v, str) for k, v in bang.items())):
                raise LoiCauHinh(f"doi_ten_cot.{nguon} phai la bang 'ten_goc: ten_chuan'")
            if len(set(bang.values())) != len(bang):
                raise LoiCauHinh(f"doi_ten_cot.{nguon}: co hai cot goc cung doi thanh mot ten chuan")
            if "ma_imdb" not in bang.values():
                raise LoiCauHinh(f"doi_ten_cot.{nguon} phai doi cot khoa ghep thanh ma_imdb")

    def _kiem_tra_du_an(self) -> None:
        """Kiem tra thong tin nhom va danh sach nguon du lieu."""
        if not str(self._lay("du_an", "nhom")).strip():
            raise LoiCauHinh("du_an.nhom khong duoc de trong")
        thanh_vien = self._lay("du_an", "thanh_vien")
        if (not isinstance(thanh_vien, list) or not thanh_vien
                or not all(str(x).strip() for x in thanh_vien)):
            raise LoiCauHinh("du_an.thanh_vien phai la danh sach MSSV, it nhat mot phan tu")
        cau_hoi = self._lay("du_an", "cau_hoi")
        if not isinstance(cau_hoi, str) or not cau_hoi.strip():
            raise LoiCauHinh("du_an.cau_hoi phai la chuoi khong rong")
        nguon = self._lay("nguon_du_lieu")
        if not isinstance(nguon, list) or not nguon:
            raise LoiCauHinh("nguon_du_lieu phai la danh sach, it nhat mot nguon")
        for i, muc in enumerate(nguon, start=1):
            if not isinstance(muc, dict) or not {"ten", "loai", "khoa"} <= set(muc):
                raise LoiCauHinh(f"nguon_du_lieu[{i}] phai co du ba khoa: ten, loai, khoa")
            if muc["khoa"] not in KHOA_DUONG_DAN:
                raise LoiCauHinh(
                    f"nguon_du_lieu[{i}].khoa = {muc['khoa']!r} khong co trong duong_dan")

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
