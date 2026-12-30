"""Colors and sources of the figures of case 24. In the line plots a reference is orange, this code is
blue, and a comparison that is not a reference is grey. Every figure names its sources at the bottom,
with their links. Where the 1D reference is missing, a warning at the top says so."""

import shutil
from pdb import set_trace as st

import matplotlib.pyplot as plt

reference_color = "#f47230"
this_code_color = "#257de0"
comparison_color = "#8c8c8c"  # shown next to this code, but not a reference
grid_color = "#e7e7e7"

fmi_tool_url = "https://space.fmi.fi/MIRACLE/iono_1D.php"
paper_url = "https://doi.org/10.1186/BF03352468"

footer_font_size = 10
footer_line_height = 0.22  # inches
top_margin = 0.08  # inches, room for the border of the warning box
warning_box = {"facecolor": "#fdefc8", "edgecolor": "#fbb315", "linewidth": 2}


def use_latex_if_installed() -> None:
    use_latex = shutil.which("latex") is not None
    plt.rcParams.update({"text.usetex": use_latex, "font.family": "serif"})


def tex(text: str) -> str:
    """text with the characters that LaTeX takes as commands escaped."""
    if plt.rcParams["text.usetex"]:
        return text.replace("_", r"\_").replace("%", r"\%")
    return text


def set_title_with_warning(figure: plt.Figure, warning: str, title: str) -> None:
    """Title of the figure in a warning box: the warning, bold, above the title."""
    first_line = tex(warning)
    if plt.rcParams["text.usetex"]:
        first_line = r"\textbf{" + first_line + "}"
    figure.suptitle(f"{first_line}\n{title}", bbox=warning_box)


def add_sources_footer(figure: plt.Figure, sources: list[tuple[str, str]]) -> None:
    """One line per source below the plots, each a link. sources: (text, url), in order.

    The figure needs the constrained layout.
    """
    line_height = footer_line_height / figure.get_figheight()  # fraction of the height
    footer_height = (len(sources) + 0.5) * line_height
    free_height = 1 - footer_height - top_margin / figure.get_figheight()
    figure.get_layout_engine().set(rect=(0, footer_height, 1, free_height))
    for line_index, (text, url) in enumerate(sources):
        figure.text(
            0.01,
            footer_height - (line_index + 1) * line_height,
            tex(f"{text}: {url}"),
            fontsize=footer_font_size,
            url=url,
        )
