import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ESRGAN_PATTERN = re.compile(
    r"iter (?P<iteration>\d+)/\d+ .*?"
    r"L_G=(?P<generator>[0-9.]+) "
    r"\(per=(?P<perceptual>[0-9.]+), "
    r"gan=(?P<adversarial>[0-9.]+), "
    r"l1=(?P<pixel>[0-9.]+)\) "
    r"L_D=(?P<discriminator>[0-9.]+)"
)


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    radius = window // 2
    return np.array(
        [
            np.median(values[max(0, i - radius) : min(len(values), i + radius + 1)])
            for i in range(len(values))
        ]
    )


def parse_esrgan_log(path: Path) -> dict[str, np.ndarray]:
    rows = [match.groupdict() for match in ESRGAN_PATTERN.finditer(path.read_text(errors="replace"))]
    if not rows:
        raise ValueError(f"Aucune ligne ESRGAN reconnue dans {path}")

    return {
        key: np.array([float(row[key]) for row in rows])
        for key in rows[0]
    }


def plot_curves(data: dict[str, np.ndarray], output: Path, window: int) -> None:
    iterations = data["iteration"]
    floor = 1e-4
    discriminator = np.clip(data["discriminator"], floor, None)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)

    generator_curves = [
        ("generator", "#c23b2a", r"$L_G$"),
        ("perceptual", "#2474b5", r"$L_{perceptuelle}$"),
        ("pixel", "#2e8b57", r"$L_1$"),
    ]
    for key, color, label in generator_curves:
        axes[0].plot(iterations, data[key], color=color, alpha=0.18, linewidth=0.8)
        axes[0].plot(
            iterations,
            rolling_median(data[key], window),
            color=color,
            linewidth=1.8,
            label=label,
        )

    axes[0].set_title("ESRGAN : pertes du générateur", fontweight="bold")
    axes[0].set_ylabel("Valeur")
    axes[0].legend(ncol=3, frameon=True, framealpha=0.92, facecolor="white", loc="upper right")
    axes[0].grid(alpha=0.25)

    adversarial_curves = [
        (data["adversarial"], "#7b3294", r"$L_{GAN}$"),
        (discriminator, "#d95f02", r"$L_D$"),
    ]
    for values, color, label in adversarial_curves:
        axes[1].plot(iterations, values, color=color, alpha=0.20, linewidth=0.8)
        axes[1].plot(
            iterations,
            rolling_median(values, window),
            color=color,
            linewidth=2.0,
            label=f"{label} - médiane glissante",
        )

    axes[1].set_yscale("log")
    axes[1].set_title("ESRGAN : pertes adversariale et du discriminateur", fontweight="bold")
    axes[1].set_xlabel("Itération")
    axes[1].set_ylabel("Valeur (échelle logarithmique)")
    axes[1].legend(frameon=True, framealpha=0.92, facecolor="white", loc="upper right")
    axes[1].grid(alpha=0.25, which="both")
    axes[1].text(
        0.01,
        0.03,
        r"Valeurs $L_D=0{,}0000$ affichées à $10^{-4}$",
        transform=axes[1].transAxes,
        fontsize=9,
        color="#555555",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace les courbes d'entraînement ESRGAN.")
    parser.add_argument("--log", type=Path, required=True, help="Journal d'entraînement ESRGAN")
    parser.add_argument("--output", type=Path, required=True, help="Image PNG à produire")
    parser.add_argument("--window", type=int, default=11, help="Fenêtre impaire de médiane glissante")
    args = parser.parse_args()

    if args.window < 1 or args.window % 2 == 0:
        parser.error("--window doit être un entier impair positif")

    plot_curves(parse_esrgan_log(args.log), args.output, args.window)


if __name__ == "__main__":
    main()
