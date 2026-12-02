"""Build the Vietnamese slide deck. Requires python-pptx, Pillow and matplotlib.

If matplotlib is in a separate environment, set DE5_MATH_PYTHON to that
environment's Python executable. Formulas are rendered into temporary PNGs.
"""
from pathlib import Path
from io import BytesIO
import json
import os
import subprocess
import sys

REPORT = Path(__file__).resolve().parents[1]
OUT = REPORT / "slides" / "de5_slides.pptx"


def render_formula(code):
    from matplotlib import rc_context
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import math_to_image

    with rc_context({"savefig.transparent": True}):
        math_to_image("$" + code + "$", sys.stdout.buffer, dpi=240, format="png",
                      prop=FontProperties(size=25, math_fontfamily="stix"), color="#172E44")


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "formula":
    render_formula(sys.argv[2])
    raise SystemExit


from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

W, H = 40 / 3, 7.5
BG, INK, MUTED, TEAL = "F7F9FB", "172E44", "475B6B", "006782"
WHITE, SOFT, RULE, GOLD = "FFFFFF", "DFF1F3", "D2E0E7", "F5C97A"
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
prs.core_properties.title = "Đề tài 5 – Định giá căn hộ chung cư Hà Nội"
prs.core_properties.author = "Lê Quang Thọ, Đặng Phương Nam"


def color(hex_code):
    return RGBColor.from_string(hex_code)


def rect(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.fill.background()
    return shape


def txt(slide, value, x, y, w, h, size=21, fill=INK, bold=False, align=None, name=None):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        shape.name = name
    frame = shape.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        p.space_after = Pt(0)
        p.space_before = Pt(0)
        p.line_spacing = 1.08
        p.font.name, p.font.size, p.font.bold = "Arial", Pt(size), bold
        p.font.color.rgb = color(fill)
        if align is not None:
            p.alignment = align
    return shape


def base(section, title, source, subtitle=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color(BG)
    txt(s, section.upper(), .67, .38, 12, .26, 11.5, TEAL, True)
    txt(s, title, .67, .83, 12, .61, 30, bold=True, name="Title")
    if subtitle:
        txt(s, subtitle, .68, 1.49, 11.96, .48, 16, MUTED, name="Subtitle")
    rect(s, .67, 6.99, 12, .011, RULE)
    txt(s, source, .67, 7.09, 11.4, .22, 9.5, MUTED)
    txt(s, f"{len(prs.slides):02}", 12.08, 7.08, .58, .25, 10, TEAL, True, PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = source
    return s


def picture(slide, path, x, y, w, h):
    if hasattr(path, "seek"):
        path.seek(0)
    with Image.open(path) as image:
        iw, ih = image.size
    scale = min(w / iw, h / ih)
    ww, hh = iw * scale, ih * scale
    if hasattr(path, "seek"):
        path.seek(0)
    return slide.shapes.add_picture(path if hasattr(path, "seek") else str(path),
                                    Inches(x + (w-ww)/2), Inches(y + (h-hh)/2), Inches(ww), Inches(hh))


def eq(slide, code, x, y, w, h, size=24, centered=False):
    python = os.environ.get("DE5_MATH_PYTHON", sys.executable)
    data = subprocess.check_output([python, str(Path(__file__)), "formula", code])
    file = BytesIO(data)
    with Image.open(file) as image:
        iw, ih = image.size
    wanted = min(w, iw / 240 * size / 25, h * iw / ih)
    left = x + (w - wanted) / 2 if centered else x
    shape = picture(slide, file, left, y, wanted, h)
    shape.name = "Công thức"
    return shape


def bands(slide, items, y=2.12, height=4.55):
    row = height / len(items)
    for i, (label, value) in enumerate(items):
        top = y + i * row
        if i:
            rect(slide, .69, top-.10, 11.96, .012, RULE)
        txt(slide, label, .72, top+.07, 2.49, row-.12, 17.5, TEAL, True)
        txt(slide, value, 3.30, top+.07, 9.23, row-.15, 20)


def steps(slide, entries, y=2.09, height=4.66):
    row = height / len(entries)
    for i, (line, formula) in enumerate(entries):
        top = y + i * row
        if i:
            rect(slide, .68, top-.08, 11.98, .012, RULE)
        txt(slide, line, .71, top+.02, 11.9, .43, 18)
        if formula:
            eq(slide, formula, .87, top+.47, 11.6, row-.50, 24)


def table(slide, headers, rows, widths, y=2.11, height=3.65, size=17, focus=()):
    x = .68
    shape = slide.shapes.add_table(len(rows)+1, len(headers), Inches(x), Inches(y),
                                   Inches(11.97), Inches(height))
    t = shape.table
    for c, width in zip(t.columns, widths):
        c.width = Inches(width * 11.97)
    for i, values in enumerate([headers, *rows]):
        t.rows[i].height = Inches(height / (len(rows)+1))
        for j, value in enumerate(values):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(INK if i == 0 else SOFT if i - 1 in focus else WHITE if i % 2 else "ECF2F5")
            cell.margin_left = cell.margin_right = Inches(.12)
            cell.margin_top = cell.margin_bottom = Inches(.035)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text = str(value)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            p.font.name, p.font.size, p.font.bold = "Arial", Pt(size), i == 0 or i-1 in focus
            p.font.color.rgb = color(WHITE if i == 0 else INK)
    return t


def graphic(slide, filename, summary, *, wide=False):
    path = REPORT / "figures" / filename
    if wide:
        picture(slide, path, .70, 2.01, 11.94, 4.20)
        txt(slide, summary, .71, 6.29, 11.9, .55, 16, MUTED)
    else:
        picture(slide, path, .69, 1.99, 8.11, 4.70)
        rect(slide, 8.95, 2.15, .014, 4.37, RULE)
        txt(slide, summary, 9.23, 2.40, 3.34, 4.05, 19, INK)


def data(name):
    return json.loads((REPORT.parent / "results" / (name + ".json")).read_text(encoding="utf-8"))


def num(x, decimals=4):
    return f"{x:.{decimals}f}".replace(".", ",")


def pair(values, decimals=4):
    return " ± ".join(num(v, decimals) for v in values)


def integer(x):
    return f"{x:,}".replace(",", ".")


def build():
    c, d = data("part_c"), data("part_d")
    en, prices, hpo = data("d2_enrich"), data("d2_prices"), data("d4_hpo")
    src_a = "Báo cáo LaTeX, Phần A"
    src_b = "Báo cáo LaTeX, Phần B"
    src_c = "Báo cáo LaTeX, Phần C và results/part_c.json"
    src_d = "Báo cáo LaTeX, Phần D và results/part_d.json"

    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color(INK)
    rect(s, 9.42, 0, 3.92, 7.5, "163D52")
    for x, y, w, h, shade in [(9.71, 3.45, .94, 3.27, "25617A"), (10.71, 2.08, 1.03, 4.64, "347C91"),
                                (11.80, 2.93, 1.06, 3.79, "286780")]:
        rect(s, x, y, w, h, shade)
        for row in range(int((h-.35)/.53)):
            for col in range(2):
                rect(s, x+.18+col*.30, y+.30+row*.53, .14, .18, GOLD if (row+col) % 4 == 0 else "76A9B8")
    rect(s, 9.63, 6.75, 3.35, .023, "76A9B8")
    txt(s, "ĐỒ ÁN HỌC MÁY   /   ĐỀ TÀI 5", .75, .76, 8.45, .30, 13, GOLD, True)
    txt(s, "Cây quyết định và các\nphương pháp tổ hợp", .72, 1.50, 8.58, 2.00, 42, WHITE, True, name="Title")
    txt(s, "Định giá căn hộ chung cư Hà Nội", .76, 3.83, 8.48, .59, 26, "DFF1F3", name="Subtitle")
    rect(s, .78, 5.00, .65, .03, GOLD)
    txt(s, "Nhóm 2\nLê Quang Thọ (232631054)\nĐặng Phương Nam (232631034)", .76, 5.30, 8.45, 1.52, 19, WHITE)

    s = base("Giới thiệu", "Hai bài toán định giá căn hộ", "Báo cáo LaTeX, Giới thiệu và Phần D",
             "Dự đoán log của giá rao bán trên mỗi mét vuông")
    bands(s, [("Theo không gian", "Định giá tại phường/xã chưa xuất hiện trong tập huấn luyện."),
              ("Theo thời gian", "Định giá các tin đăng cuối kỳ từ dữ liệu các tuần trước."),
              ("Nội dung", "Phương pháp và cài đặt (A), chứng minh (B), bài tập kiểm chứng (C) và ứng dụng tại Hà Nội (D).")])

    s = base("Ký hiệu", "Quy ước ký hiệu", "Báo cáo LaTeX, Quy ước ký hiệu")
    steps(s, [("Kỳ vọng, xác suất và logarit tự nhiên", r"\mathbb{E},\quad \Pr,\qquad \log=\ln,\quad 0\log 0=0"),
              ("Nghiệm tối ưu và phần dương", r"x^\star,\qquad (t)_+=\max\{t,0\}"),
              ("Mẫu huấn luyện, trọng số mẫu và số cây", r"\{(x_i,y_i)\}_{i=1}^n,\quad x_i\in\mathbb{R}^d,\quad w_i\geq 0,\quad B"),
              ("Phương sai, hiệp phương sai và hàm chỉ thị", r"\mathrm{Var}(T),\qquad \mathrm{Cov}(T_b,T_c),\qquad \mathbf{1}\{\cdot\}")])

    s = base("A · Lý thuyết", "CART chọn ngưỡng tách tại từng nút", src_a + ".1")
    steps(s, [("Mỗi phép tách nhị phân chia nút t theo đặc trưng j và ngưỡng s.",
               r"t_L=\{x\in t:x_j\leq s\},\qquad t_R=t\setminus t_L"),
              ("Chọn phép tách có độ giảm tạp chất lớn nhất.",
               r"(j^\star,s^\star)=\arg\max_{j,s}\Delta I(j,s),\quad \Delta I=I(t)-\frac{w_L}{w_t}I(t_L)-\frac{w_R}{w_t}I(t_R)"),
              ("Sắp xếp theo đặc trưng rồi quét tổng tích lũy để đánh giá các ngưỡng.",
               r"O(d\,n\log n)")])

    s = base("A · Lý thuyết", "Gini, entropy và MSE tại nút", src_a + ".1")
    steps(s, [("Gini và entropy dùng tỷ lệ có trọng số của từng lớp.", r"G(p)=1-\sum_{k=1}^Kp_k^2,\qquad H(p)=-\sum_{k=1}^Kp_k\log p_k"),
              ("Hồi quy dùng MSE có trọng số quanh trung bình của nút.",
               r"I(t)=\frac{1}{w_t}\sum_{i\in t}w_i(y_i-\bar y_t)^2"),
              ("Giá trị dự đoán tối ưu trong mỗi lá là trung bình có trọng số.",
               r"c_m^\star=\bar y_{R_m}")])

    s = base("A · Lý thuyết", "Cắt tỉa theo độ phức tạp chi phí", src_a + ".1")
    steps(s, [("Phạt số lá để cân bằng độ khớp và độ phức tạp.",
               r"R_\alpha(T)=R(T)+\alpha|\tilde T|,\qquad R(t)=\frac{w_t}{w_{\mathrm{goc}}}I(t)"),
              ("Thay cây con gốc t bằng lá t không làm tăng chi phí khi α ≥ g(t).",
               r"g(t)=\frac{R(t)-R(T_t)}{|\tilde T_t|-1}"),
              ("Weakest-link cắt nút có g(t) nhỏ nhất, rồi cập nhật các nút tổ tiên.",
               r"0=\alpha_0<\alpha_1<\cdots")])

    s = base("A · Lý thuyết", "Bagging, rừng ngẫu nhiên và OOB", src_a + ".2")
    steps(s, [("Bagging huấn luyện B cây trên các mẫu bootstrap và lấy trung bình dự đoán.",
               r"\hat f(x)=\frac{1}{B}\sum_{b=1}^B T_b(x)"),
              ("Rừng ngẫu nhiên chỉ xét m đặc trưng rút ngẫu nhiên tại mỗi nút.",
               r"m<d"),
              ("OOB dự đoán mỗi mẫu bằng các cây có bootstrap không chứa mẫu đó.",
               r"\Pr(i\notin S_b)=(1-1/n)^n\ \longrightarrow\ e^{-1}")])

    s = base("A · Lý thuyết", "AdaBoost cập nhật trọng số mẫu", src_a + ".3")
    steps(s, [("Khởi tạo đều, tìm cây gốc có sai số phân loại có trọng số nhỏ nhất.",
               r"D_1(i)=1/n,\qquad \varepsilon_t=\sum_iD_t(i)\mathbf{1}\{h_t(x_i)\ne y_i\}"),
              ("Tăng trọng số tương đối của những mẫu bị phân loại sai.",
               r"\alpha_t=\frac{1}{2}\ln\frac{1-\varepsilon_t}{\varepsilon_t},\qquad D_{t+1}(i)=D_t(i)e^{-\alpha_ty_ih_t(x_i)}/Z_t"),
              ("Dự đoán bằng dấu của tổng có trọng số các cây gốc.",
               r"\mathrm{sign}(F_T(x)),\qquad F_T(x)=\sum_{t=1}^T\alpha_th_t(x)")])

    s = base("A · Lý thuyết", "Gradient boosting khớp giả phần dư", src_a + ".3")
    steps(s, [("Ở mỗi vòng, khớp cây hồi quy vào gradient âm của mất mát.",
               r"r_{im}=-\left.\frac{\partial L(y_i,F)}{\partial F}\right|_{F=F_{m-1}(x_i)}"),
              ("Tính lại giá trị lá theo mất mát, rồi cập nhật với hệ số co ν.",
               r"F_m(x)=F_{m-1}(x)+\nu\sum_j\gamma_{jm}\mathbf{1}\{x\in R_{jm}\}"),
              ("Bình phương khởi tạo bằng trung bình, giá trị lá là trung bình phần dư.",
               r"L(y,F)=\frac{1}{2}(y-F)^2,\qquad F_0=\bar y,\qquad r=y-F")])

    s = base("A · Lý thuyết", "Huber giới hạn ảnh hưởng của phần dư lớn", src_a + ".3")
    steps(s, [("Với phần dư trong ngưỡng δ, dùng mất mát bình phương.",
               r"L_\delta(r)=\frac{1}{2}r^2,\quad |r|\leq\delta"),
              ("Ngoài ngưỡng δ, mất mát tăng tuyến tính theo độ lớn phần dư.",
               r"L_\delta(r)=\delta(|r|-\delta/2),\quad |r|>\delta"),
              ("Khởi tạo bằng trung vị. Mỗi vòng lấy δ theo phân vị của |r|.",
               r"r_{im}=\min(\delta,\max(-\delta,y_i-F_{m-1}(x_i)))")])

    s = base("A · Lý thuyết", "Boosting bậc hai kiểu XGBoost", src_a + ".4")
    steps(s, [("Tổng hợp gradient và Hessian theo lá. Phạt số lá và độ lớn trọng số.",
               r"G_j=\sum_{i\in I_j}g_i,\quad H_j=\sum_{i\in I_j}h_i,\qquad \Omega(f)=\gamma T+\frac{\lambda}{2}\sum_jw_j^2"),
              ("Với cấu trúc cây cố định, λ co trọng số lá về 0.",
               r"w_j^\star=-\frac{G_j}{H_j+\lambda}"),
              ("Độ lợi là mức giảm mục tiêu sau khi tách lá, kể cả chi phí thêm lá γ.",
               r"\mathrm{Gain}=\frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma")])


    s = base("B · Chứng minh", "B.1  Gini và entropy lõm chặt", src_b + ".1",
             "Mệnh đề. Khi hai nút con có trọng số dương, ΔI ≥ 0 và dấu bằng chỉ khi tỷ lệ lớp giống nhau.")
    steps(s, [("Hessian của Gini xác định âm trên không gian tỷ lệ lớp.", r"\nabla^2G(p)=-2I_K"),
              ("Hàm từng tọa độ của entropy lõm chặt, kể cả khi mở rộng liên tục đến 0.",
               r"h(x)=-x\log x,\qquad h''(x)=-1/x<0\quad (x>0)"),
              ("Tỷ lệ lớp của cha là trung bình có trọng số. Áp dụng Jensen chặt.",
               r"p(t)=a\,p(t_L)+(1-a)p(t_R),\quad a=w_L/w_t\in(0,1),\qquad \Delta I\geq 0")])

    s = base("B · Chứng minh", "B.2  Phương sai của trung bình các cây", src_b + ".2",
             "Mệnh đề. Với B ước lượng cùng phương sai σ² và tương quan đôi một ρ, ta có")
    steps(s, [("Phương sai của trung bình gồm một thành phần tồn tại khi B tăng.",
               r"\mathrm{Var}\left(\frac{1}{B}\sum_b T_b\right)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2"),
              ("Khai triển theo hiệp phương sai. Có B số hạng đường chéo và B(B − 1) số hạng ngoài chéo.",
               r"\mathrm{Var}\left(\sum_bT_b\right)=\sum_b\mathrm{Var}(T_b)+\sum_{b\ne c}\mathrm{Cov}(T_b,T_c)=B\sigma^2+B(B-1)\rho\sigma^2"),
              ("Chia cho B². Lấy mẫu đặc trưng trong rừng ngẫu nhiên giúp giảm ρ.", None)])

    s = base("B · Chứng minh", "B.3  AdaBoost cực tiểu mất mát mũ", src_b + ".3",
             "Mệnh đề thứ nhất. Với 0 < ε < ½, mỗi vòng chọn cây có ε nhỏ nhất và hệ số α tối ưu.")
    steps(s, [("Đặt trọng số chưa chuẩn hóa theo mô hình hiện tại. Tách tổng theo dự đoán đúng và sai.",
               r"v_i=e^{-y_iF_{t-1}(x_i)},\quad V=\sum_i v_i,\qquad L(F_{t-1}+\alpha h)=V[(1-\varepsilon)e^{-\alpha}+\varepsilon e^\alpha]"),
              ("Với α > 0, biểu thức tăng theo ε. Theo α, biểu thức lồi chặt nên giải đạo hàm bằng 0.",
               r"-(1-\varepsilon)e^{-\alpha}+\varepsilon e^\alpha=0\quad\Longrightarrow\quad \alpha^\star=\frac{1}{2}\ln\frac{1-\varepsilon}{\varepsilon}"),
              ("Nhân trọng số với số mũ của cây mới rồi chuẩn hóa. Quy nạp từ phân phối đều.",
               r"v_i^{(t+1)}=v_i^{(t)}e^{-\alpha_ty_ih_t(x_i)},\qquad D_t(i)=v_i^{(t)}\left/\sum_k v_k^{(t)}\right.")])

    s = base("B · Chứng minh", "B.3  Cận sai số huấn luyện của AdaBoost", src_b + ".3",
             "Mệnh đề thứ hai. Với γₜ = ½ − εₜ, sai số huấn luyện bị chặn trên bởi tích các Zₜ.")
    steps(s, [("Thế αₜ vào hệ số chuẩn hóa, rồi lặp cập nhật trọng số và lấy tổng theo i.",
               r"Z_t=2\sqrt{\varepsilon_t(1-\varepsilon_t)},\qquad \frac{1}{n}\sum_i e^{-y_iF(x_i)}=\prod_tZ_t"),
              ("Mẫu dự đoán sai có biên yᵢF(xᵢ) ≤ 0, nên chỉ thị sai được chặn bởi mất mát mũ.",
               r"\frac{1}{n}\sum_i\mathbf{1}\{y_iF(x_i)\leq 0\}\leq\prod_t2\sqrt{\varepsilon_t(1-\varepsilon_t)}"),
              ("Dùng 1 − x ≤ e⁻ˣ cho từng vòng rồi nhân các cận.",
               r"Z_t=\sqrt{1-4\gamma_t^2}\leq e^{-2\gamma_t^2},\qquad \prod_tZ_t\leq\exp\left(-2\sum_t\gamma_t^2\right)")])

    s = base("B · Chứng minh", "B.4  Trọng số lá tối ưu và Gain", src_b + ".4",
             "Mệnh đề. Với cấu trúc cây cố định và Hⱼ + λ > 0 ở mọi lá, Taylor bậc hai cho nghiệm duy nhất.")
    steps(s, [("Bỏ hằng số của khai triển Taylor, nhóm theo lá và cộng các hạng chính quy.",
               r"\widetilde{\mathcal{L}}(w)=\sum_{j=1}^{T}\left[G_jw_j+\frac{1}{2}(H_j+\lambda)w_j^2\right]+\gamma T"),
              ("Giải đạo hàm từng hàm lồi một biến, rồi thế nghiệm vào mục tiêu.",
               r"w_j^\star=-\frac{G_j}{H_j+\lambda},\qquad \widetilde{\mathcal{L}}^\star(q)=-\frac{1}{2}\sum_j\frac{G_j^2}{H_j+\lambda}+\gamma T"),
              ("Lấy mục tiêu tối ưu trước tách trừ sau tách. Chi phí tăng thêm một lá là γ.",
               r"\mathrm{Gain}=\frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\right]-\gamma")])

    s = base("B · Chứng minh", "B.5  Xác suất một mẫu nằm ngoài túi", src_b + ".5",
             "Mệnh đề. Xác suất một mẫu cố định nằm ngoài túi tiến tới 36,8% khi n tăng.")
    steps(s, [("Mỗi lượt bỏ qua mẫu i với xác suất 1 − 1/n. Nhân xác suất qua n lượt độc lập.",
               r"\Pr(i\notin S_b)=\left(1-\frac{1}{n}\right)^n"),
              ("Chặn logarit rồi dùng định lý kẹp. Lấy hàm mũ cho giới hạn cần tìm.",
               r"-\frac{1}{1-1/n}\leq n\ln(1-1/n)\leq -1,\qquad (1-1/n)^n\longrightarrow e^{-1}"),
              ("Tính tuyến tính của kỳ vọng cho tỷ lệ OOB. Trên B cây độc lập, số cây OOB có kỳ vọng",
               r"B(1-1/n)^n\approx Be^{-1}")])

    s = base("A · Kết quả", "Kiểm thử đối chiếu cài đặt NumPy", src_a,
             "Báo cáo ghi nhận 59 kiểm thử trên thuật toán và kết quả đối chiếu thư viện.")
    bands(s, [("CART", "Khớp phép tách vét cạn, phân hoạch lá, dự đoán và đường cắt tỉa với sklearn."),
              ("Rừng ngẫu nhiên", "RMSE kiểm tra lệch sklearn ≤ 3%. Chênh lệch điểm OOB ≤ 0,02."),
              ("AdaBoost", "Ba vòng tính tay khớp đến 4 chữ số. Cận B.3 đúng ở mọi vòng kiểm thử."),
              ("Gradient boosting", "Mất mát bình phương khớp sklearn đến 10⁻⁸. Huber vòng đầu khớp đến 10⁻³."),
              ("Boosting bậc hai", "Khớp XGBoost exact đến 10⁻⁴ với bình phương, pseudo-Huber và logistic.")])

    s = base("A · Kết quả", "RMSE trên diabetes khớp sát thư viện", src_a + ", bảng đối chiếu diabetes",
             "442 mẫu, 10 đặc trưng. Trung bình ± độ lệch chuẩn qua 5 phần gập.")
    rows = [
        ("CART, độ sâu 4", "61,93 ± 3,42", "61,60 ± 3,24"),
        ("CART cắt tỉa", "63,57 ± 3,95", "63,57 ± 3,95"),
        ("Bagging, 100 cây", "56,60 ± 1,98", "56,41 ± 2,27"),
        ("Rừng ngẫu nhiên", "55,77 ± 2,15", "55,89 ± 1,87"),
        ("Tăng cường gradient bình phương", "55,48 ± 1,45", "55,51 ± 1,49"),
        ("Tăng cường gradient Huber", "55,52 ± 1,53", "55,39 ± 1,27"),
        ("Tăng cường bậc hai", "55,53 ± 1,49", "55,54 ± 1,49"),
    ]
    table(s, ("Mô hình", "RMSE nhóm", "RMSE thư viện"), rows, (.52, .24, .24), height=4.1)
    txt(s, "Thư viện đối chiếu gồm scikit-learn cho A.1–A.3 và XGBoost cho A.4.", .69, 6.44, 11.95, .42, 16, MUTED)

    s = base("C · Bài tập", "C.1  Gini và entropy cùng chọn Outlook", src_c,
             "PlayTennis có 14 mẫu gồm 9 Yes và 5 No. Độ lợi thông tin tính bằng nat.")
    order = ["Outlook", "Humidity", "Wind", "Temperature"]
    rows = [(f, num(c["C1"]["entropy"]["gains_root"][f]), num(c["C1"]["gini"]["gains_root"][f])) for f in order]
    table(s, ("Thuộc tính", "Độ lợi thông tin", "Độ giảm Gini"), rows, (.46, .27, .27), height=2.51, focus=(0,))
    txt(s, "Overcast là lá Yes. Sunny tách theo Humidity. Rain tách theo Wind.", .70, 4.98, 11.91, .44, 20)
    txt(s, "ID3 nhiều nhánh đúng 14/14. CART nhị phân độ sâu 2 đúng 12/14 (85,7%).", .70, 5.73, 11.91, .65, 20)

    s = base("C · Bài tập", "C.2  AdaBoost phân loại đúng sau ba vòng", src_c,
             "10 điểm với xᵢ = i. Mỗi vòng chọn một cây gốc và cập nhật phân phối.")
    stumps = ["+1 nếu x ≤ 3,5", "+1 nếu x ≤ 9,5", "−1 nếu x ≤ 6,5"]
    rows = [(i+1, stumps[i], num(r["eps"]), num(r["alpha"]), num(r["train_error"], 1), num(r["bound"]))
            for i, r in enumerate(c["C2"]["rounds"])]
    table(s, ("Vòng", "Cây gốc", "εₜ", "αₜ", "Sai số huấn luyện", "Cận B.3"), rows,
          (.10, .24, .13, .13, .22, .18), height=2.35, focus=(2,))
    txt(s, "Vòng 2 giữ sai số ở 0,3 trong khi cận giảm từ 0,9165 xuống 0,7521.", .69, 4.86, 11.90, .46, 20)
    txt(s, "Vòng 3 cho dấu dự đoán đúng ở cả 10 điểm. Số tính tay khớp cài đặt đến 4 chữ số.", .69, 5.59, 11.90, .86, 20)

    s = base("C · Bài tập", "C.3  MDI xếp ID ngẫu nhiên ở hạng 3/25", src_c,
             "Thử nghiệm trên 12.141 tin, thêm một cột ID hoán vị ngẫu nhiên.")
    graphic(s, "c3_importance.png",
            "ID đứng hạng 3 theo MDI, hạng 25 theo hoán vị và hạng 12 theo SHAP. Hoán vị ID trên tập kiểm tra làm ΔMSE gần 0.",
            wide=True)

    s = base("C · Bài tập", "C.4  OOB và CV gần nhau từ khoảng 50 cây", src_c,
             "Rừng ngẫu nhiên 100 cây trên 12.141 tin. CV dùng 5 phần gập ngẫu nhiên.")
    oob = c["C4"]
    graphic(s, "c4_oob_vs_cv.png", f"Tại 100 cây, RMSE log OOB là {num(oob['oob_mean'][-1])}, CV là {num(oob['cv_mean'][-1])}.\n\n"
            "Khi ít cây, mỗi mẫu chỉ nhận dự đoán OOB từ khoảng 37% số cây.")


    s = base("D · Ứng dụng", "D.1  Từ tin rao đến tập dữ liệu mô hình", src_d + " và results/d2_prices.json",
             "Nguồn TN8203 từ batdongsan.com.vn, tin đăng 31/01–11/03/2024.")
    bands(s, [("15.145 tin", f"Sau khi bỏ trùng mã, còn {integer(prices['n_raw_unique'])} mã tin khác nhau. "
               f"{integer(prices['n_thoathuan'])} tin ghi “thỏa thuận” (17,9%), thiếu giá để đánh giá."),
              ("12.141 tin", "Quy đổi về triệu đồng/m², lọc diện tích 15–500 m² và giá/m² ngoài phân vị 0,5%–99,5%. "
               f"Đối chiếu quy đổi khớp trong 1% ở {integer(prices['agree_within_1pct'])}/{integer(prices['n_compared'])} tin."),
              (f"{integer(d['n'])} tin", "Bỏ 2.499 tin trùng gần đúng trước khi chia, giữ lần đăng muộn nhất."),
              ("24 đặc trưng", "Thuộc tính căn hộ, biến phân loại và 12 cờ tiện ích từ văn bản tin.")])

    s = base("D · Ứng dụng", "D.2  Chuẩn hóa địa chỉ và bổ sung OSM", "Báo cáo LaTeX, D.2 và results/d2_enrich.json",
             f"Mã hóa địa lý {integer(en['n_locations'])} tổ hợp dự án–phường–quận để bổ sung 4 đặc trưng.")
    pct = [num(100*n/en["n_listings"], 1) for n in en["geocode_level"].values()]
    bands(s, [("Tọa độ", f"{pct[0]}% ở cấp dự án, {pct[1]}% ở cấp phường, {pct[2]}% về tâm quận."),
              ("Phường/xã 2025", f"Ánh xạ theo Nghị quyết 1656 và địa chỉ OSM. Có {en['n_ward2025']} phường/xã và 2 nhóm khuyết tên phường."),
              ("4 đặc trưng", "Khoảng cách tới Hồ Gươm, ga metro gần nhất, công viên gần nhất và số trường trong 1 km."),
              ("Điểm OSM", f"{en['osm_points']['metro']} ga metro, {integer(en['osm_points']['school'])} trường học, {integer(en['osm_points']['park'])} công viên.")])

    s = base("D · Ứng dụng", "D.3  Mô hình và hai giao thức đánh giá", src_d,
             "So sánh 7 mô hình trên 28 đặc trưng, gồm 24 đặc trưng từ tin và 4 đặc trưng OSM.")
    bands(s, [("Mô hình", "Mốc trung bình, hedonic Ridge, CART, rừng ngẫu nhiên và boosting bậc hai. "
               "Hai tổ hợp được so với bản thư viện."),
              ("Không gian", f"5 phần gập theo {d['n_groups']} nhóm. Các tin cùng nhóm chỉ xuất hiện ở một phía trong mỗi lần chia."),
              ("Thời gian", f"Huấn luyện {integer(hpo['n_train'])} tin trước 04/03/2024, kiểm tra {integer(d['n_test_temporal'])} tin từ 04/03. "
               "Lặp 5 hạt giống cho mô hình ngẫu nhiên."),
              ("Thước đo", "RMSE trên log giá/m² và MAPE trên giá/m² gốc, báo cáo trung bình ± độ lệch chuẩn.")])

    s = base("D · Ứng dụng", "D.4  HPO dùng 30 lần thử mỗi phương pháp", "Báo cáo LaTeX, D.4 và results/d4_hpo.json",
             "XGBoost, 3 phần gập theo phường trên các tuần huấn luyện, lặp 5 hạt giống.")
    graphic(s, "d4_hpo.png", "Lưới duyệt 30 cấu hình trong 3 chiều. Ngẫu nhiên và TPE tìm trong 7 chiều.\n\n"
            "Chọn số cây bằng dừng sớm. Tập tuần cuối chỉ dùng kiểm tra sau khi chọn.")

    s = base("D · Ứng dụng", "D.4  Điểm kiểm định chênh cỡ 10⁻³", "Báo cáo LaTeX, D.4 và results/d4_hpo.json",
             "Trung bình ± độ lệch chuẩn qua 5 hạt giống. Chọn cấu hình bằng RMSE kiểm định.")
    rows = [(name, pair(hpo["methods"][key]["val_rmse"]), pair(hpo["methods"][key]["test_rmse"]))
            for key, name in [("grid", "Tìm kiếm lưới"), ("random", "Tìm kiếm ngẫu nhiên"), ("tpe", "Optuna TPE")]]
    table(s, ("Phương pháp", "RMSE kiểm định", "RMSE tuần cuối"), rows, (.42, .29, .29), height=2.42, focus=(0,))
    hp = d["hp"]
    p = hp["params"]
    txt(s, f"Cấu hình tốt nhất trong 15 lần chạy đạt RMSE kiểm định {num(hp['val_rmse'])} với {hp['n_estimators']} cây.",
        .70, 4.90, 11.91, .44, 19, TEAL, True)
    txt(s, f"Độ sâu {p['max_depth']}, η = {num(p['learning_rate'], 3)}, min_child_weight = {num(p['min_child_weight'], 2)}, "
        f"subsample = {num(p['subsample'], 2)}, colsample_bytree = {num(p['colsample_bytree'], 2)}, "
        f"λ = {num(p['reg_lambda'], 2)}, γ XGBoost = {num(p['gamma'], 3)}.", .70, 5.60, 11.91, .9, 18)

    models = [(key.split(", tham số")[0] + ")" if ", tham số" in key else key, value)
              for key, value in d["models"].items()]
    for protocol, title, subtitle, best, finding in [
        ("spatial", "D.5  Boosting bậc hai dẫn đầu theo không gian",
         "Kiểm định chéo 5 phần gập theo phường/xã. Các mô hình dùng đủ 28 đặc trưng.", 4,
         "CART đơn lẻ có RMSE 0,3396, cao hơn mốc trung bình 0,3348."),
        ("temporal", "D.5  Rừng ngẫu nhiên dẫn đầu theo thời gian",
         "Tập tuần cuối và 5 hạt giống. Các mô hình tất định có độ lệch chuẩn bằng 0.", 3,
         "1.395/1.433 tin kiểm tra (97,3%) thuộc các dự án đã thấy trong tập huấn luyện."),
    ]:
        s = base("D · Ứng dụng", title, src_d, subtitle)
        rows = [(name, pair(metrics[f"{protocol}_rmse"]), pair(metrics[f"{protocol}_mape"], 1))
                for name, metrics in models]
        table(s, ("Mô hình", "RMSE log", "MAPE (%)"), rows, (.49, .26, .25), height=4.1, focus=(best,))
        txt(s, finding, .7, 6.42, 11.9, .42, 16, MUTED)

    s = base("D · Ứng dụng", "D.5  OSM giảm sai số cây theo thời gian", src_d,
             "RMSE log trung bình khi dùng hoặc bỏ bốn đặc trưng không gian.")
    rows = []
    for name, before in d["without_geo"].items():
        after = d["models"][name]
        rows.append((name.split(", tham số")[0].rstrip(")") + (")" if "(" in name else ""),
                     *(num(stats[f"{scope}_rmse"][0]) for scope in ("spatial", "temporal") for stats in (before, after))))
    table(s, ("Mô hình", "KG bỏ OSM", "KG có OSM", "TG bỏ OSM", "TG có OSM"),
          rows, (.32, .17, .17, .17, .17), height=2.28, focus=(1, 2))
    txt(s, "Theo thời gian, MAPE của rừng nhóm giảm từ 15,5% xuống 11,2%, còn XGBoost từ 15,5% xuống 11,9%.",
        .71, 4.75, 11.88, .70, 19)
    txt(s, "Theo không gian, RMSE tăng nhẹ ở cả ba mô hình. Mức tăng nhỏ hơn độ lệch chuẩn giữa các phần gập.",
        .71, 5.78, 11.88, .83, 19)

    s = base("D · Ứng dụng", "D.5  Quận/huyện đứng đầu theo SHAP", src_d,
             f"TreeSHAP cho XGBoost trên {integer(d['n_test_temporal'])} tin kiểm tra theo thời gian.")
    shap = d["interpret"]["shap_mean_abs"]
    graphic(s, "d5_shap.png",
            f"Trung bình |SHAP| lớn nhất ở Quận/Huyện ({num(shap['Quận/Huyện'])}), tiếp theo là "
            f"khoảng cách Hồ Gươm ({num(shap['Khoảng cách Hồ Gươm (km)'])}) và diện tích ({num(shap['Diện tích'])}).",
            wide=True)

    s = base("D · Ứng dụng", "D.5  PDP của rừng ngẫu nhiên nhóm", src_d,
             "Quét phân vị 5%–95% của từng đặc trưng. Trục giá tính bằng triệu đồng/m².")
    graphic(s, "d5_pdp.png", "PDP giảm rõ khi khoảng cách tới Hồ Gươm qua 7–8 km. PDP có thể tạo tổ hợp địa lý hiếm gặp khi các biến tương quan.",
            wide=True)

    s = base("Kết luận", "Kết quả phụ thuộc vào cách chia dữ liệu", "Báo cáo LaTeX, Kết luận và D.5",
             "Cài đặt NumPy khớp sát thư viện, còn hai giao thức đo hai khả năng dự đoán khác nhau.")
    bands(s, [("Phường chưa gặp", "Boosting bậc hai của nhóm có RMSE log 0,2613 và MAPE 20,0%."),
              ("Tin tuần cuối", "Rừng ngẫu nhiên của nhóm có RMSE log 0,1610 và MAPE 11,2%."),
              ("Đặc trưng OSM", "Hiệu quả tập trung ở giao thức theo thời gian, nơi phần lớn dự án đã có trong tập huấn luyện."),
              ("Giới hạn", "Dữ liệu gồm giá rao từ một nguồn trong 6 tuần. Tọa độ cấp phường hoặc quận làm giảm độ chính xác địa lý.")])

    prs.save(OUT)
    check = Presentation(OUT)
    assert 25 <= len(check.slides) <= 35 and check.slide_width * 9 == check.slide_height * 16
    for slide in check.slides:
        for shape in slide.shapes:
            assert shape.left >= 0 and shape.top >= 0
            assert shape.left + shape.width <= check.slide_width + Inches(.015)
            assert shape.top + shape.height <= check.slide_height + Inches(.015)
            if shape.has_text_frame:
                assert "\\" not in shape.text
    print(f"{OUT.name}: {len(check.slides)} slides, 16:9")


if __name__ == "__main__":
    build()
