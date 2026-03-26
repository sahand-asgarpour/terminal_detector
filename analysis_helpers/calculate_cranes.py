"""
Crane number estimation analysis for Port of Rotterdam terminals.

Fits linear and polynomial regression models to predict crane counts from
quay length, then generates an HTML report with plots and data tables.
"""

import base64
import os
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _get_terminal_data() -> dict[str, tuple[int, int]]:
    """
    Return the hardcoded 14-terminal dataset for the Port of Rotterdam.

    Returns
    -------
    dict[str, tuple[int, int]]
        Mapping of terminal name → ``(waterway_length_m, crane_count)``.
    """
    return {
        "Rotterdam World Gateway (RWG)": (1700, 16),
        "APM Terminals Maasvlakte II": (1500, 13),  # 10 deepsea + 3 barge
        "Hutchison Ports ECT Euromax": (1500, 16),
        "Rotterdam Container Terminal": (400, 3),
        "APM Terminals Rotterdam": (1600, 14),
        "Delta Container Services": (260, 2),
        "Hutchison Ports ECT Delta": (3600, 34),
        "Hutchison Ports ECT Delta Barge": (890, 3),
        "Broekman Distriport": (635, 8),
        "Waalhaven Botlek Terminal": (300, 2),
        "CTT Rotterdam": (150, 3),
        "Matrans Rotterdam Terminal": (1180, 5),
        "Rotterdam Short Sea Terminals": (1800, 14),
        "Barge Center Waalhaven": (225, 2),
    }


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------

def _fit_linear_model(
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    """
    Fit a linear regression model and return results.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n, 1)``.
    y : np.ndarray
        Target array of shape ``(n,)``.

    Returns
    -------
    dict
        Keys: ``model``, ``r2``, ``equation``, ``predictions``.
    """
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    slope = model.coef_[0]
    intercept = model.intercept_
    equation = f"Cranes = {slope:.4f} * Quay + {intercept:.4f}"
    return {
        "model": model,
        "r2": r2,
        "equation": equation,
        "predictions": y_pred,
    }


def _fit_polynomial_model(
    X: np.ndarray,
    y: np.ndarray,
    degree: int = 2,
) -> dict:
    """
    Fit a polynomial regression model of the given *degree* and return results.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n, 1)``.
    y : np.ndarray
        Target array of shape ``(n,)``.
    degree : int, optional
        Polynomial degree (default 2).

    Returns
    -------
    dict
        Keys: ``model``, ``poly``, ``r2``, ``equation``, ``predictions``.
    """
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    model = LinearRegression()
    model.fit(X_poly, y)
    y_pred = model.predict(X_poly)
    r2 = r2_score(y, y_pred)
    coefs = model.coef_
    intercept = model.intercept_
    equation = (
        f"Cranes = {coefs[2]:.6f} * Quay^2 "
        f"+ {coefs[1]:.4f} * Quay + {intercept:.4f}"
    )
    return {
        "model": model,
        "poly": poly,
        "r2": r2,
        "equation": equation,
        "predictions": y_pred,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _create_regression_plot(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    lin_info: dict,
    poly_info: dict,
) -> str:
    """
    Create a scatter plot with linear and polynomial fit lines.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n, 1)``.
    y : np.ndarray
        Target array of shape ``(n,)``.
    names : list[str]
        Terminal names for annotation.
    lin_info : dict
        Result dict from :func:`_fit_linear_model`.
    poly_info : dict
        Result dict from :func:`_fit_polynomial_model`.

    Returns
    -------
    str
        Base64-encoded PNG image string.
    """
    X_range = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_lin_range = lin_info["model"].predict(X_range)
    y_poly_range = poly_info["model"].predict(poly_info["poly"].transform(X_range))

    plt.figure(figsize=(12, 8))
    plt.scatter(X, y, color="blue", label="Actual Data", zorder=5)

    plt.plot(
        X_range, y_lin_range, color="green", linestyle="--", linewidth=2,
        label=f"Linear Fit ($R^2={lin_info['r2']:.4f}$)",
    )
    plt.plot(
        X_range, y_poly_range, color="red", linewidth=2,
        label=f"Polynomial (Deg 2) Fit ($R^2={poly_info['r2']:.4f}$)",
    )

    for i, txt in enumerate(names):
        plt.annotate(
            txt, (X[i][0], y[i]),
            xytext=(5, 5), textcoords="offset points", fontsize=8, alpha=0.7,
        )

    plt.xlabel("Quay Length (m)")
    plt.ylabel("Number of Cranes")
    plt.title("Quay Length vs Crane Number (Port of Rotterdam - 14 Terminals)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    buf = BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plot_base64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close()

    return plot_base64


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _generate_html_report(
    names: list[str],
    X: np.ndarray,
    y: np.ndarray,
    lin_info: dict,
    poly_info: dict,
    plot_base64: str,
    output_dir: str,
) -> str:
    """
    Build and save an HTML report summarising the regression analysis.

    Parameters
    ----------
    names : list[str]
        Terminal names.
    X : np.ndarray
        Feature matrix (quay lengths).
    y : np.ndarray
        Target array (crane counts).
    lin_info : dict
        Linear model results.
    poly_info : dict
        Polynomial model results.
    plot_base64 : str
        Base64-encoded plot image.
    output_dir : str
        Directory to write the HTML file into.

    Returns
    -------
    str
        Absolute path to the saved HTML report.
    """
    os.makedirs(output_dir, exist_ok=True)
    html_path = os.path.join(output_dir, "estimation_report.html")

    # Build table rows
    table_rows = "".join(
        f"<tr><td>{name}</td><td>{quay}</td><td>{crane}</td></tr>"
        for name, quay, crane in zip(names, X.flatten(), y)
    )

    html_content = f"""
    <html>
    <head>
        <title>Crane Number Estimation Report - Port of Rotterdam</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            h1, h2 {{ color: #2c3e50; }}
            .container {{ width: 80%; margin: auto; }}
            .results {{ background-color: #ecf0f1; padding: 20px; border-radius: 5px; margin-bottom: 20px; }}
            table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #34495e; color: white; }}
            tr:nth-child(even) {{ background-color: #f2f2f2; }}
            .plot {{ text-align: center; margin-top: 20px; }}
            img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 5px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Crane Estimation Analysis</h1>
            <p>Analysis of crane numbers based on quay length for 14 container terminals in the Port of Rotterdam.</p>

            <div class="results">
                <h2>Regression Models</h2>
                <p><strong>Linear Regression:</strong><br>
                <code>{lin_info['equation']}</code><br>
                R² Score: <strong>{lin_info['r2']:.4f}</strong></p>

                <p><strong>Polynomial Regression (Degree 2):</strong><br>
                <code>{poly_info['equation']}</code><br>
                R² Score: <strong>{poly_info['r2']:.4f}</strong></p>
            </div>

            <div class="plot">
                <h2>Regression Plot</h2>
                <img src="data:image/png;base64,{plot_base64}" alt="Regression Plot">
            </div>

            <h2>Data Points</h2>
            <table>
                <tr>
                    <th>Terminal Name</th>
                    <th>Quay Length (m)</th>
                    <th>Cranes</th>
                </tr>
                {table_rows}
            </table>
        </div>
    </body>
    </html>
    """

    with open(html_path, "w") as f:
        f.write(html_content)

    return html_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calculate_cranes_expanded() -> None:
    """
    Run the full crane-estimation analysis pipeline.

    Steps:
    1. Load the hardcoded 14-terminal dataset.
    2. Fit linear and polynomial (degree 2) regression models.
    3. Generate a regression plot.
    4. Save an HTML report with model equations, plot, and data table.
    """
    # 1. Load data
    data = _get_terminal_data()
    names = list(data.keys())
    X = np.array([v[0] for v in data.values()]).reshape(-1, 1)
    y = np.array([v[1] for v in data.values()])

    # 2. Fit models
    lin_info = _fit_linear_model(X, y)
    poly_info = _fit_polynomial_model(X, y, degree=2)

    # 3. Plot
    plot_base64 = _create_regression_plot(X, y, names, lin_info, poly_info)

    # 4. Report
    output_dir = r"C:\repos\terminal_detector\model_building"
    html_path = _generate_html_report(
        names, X, y, lin_info, poly_info, plot_base64, output_dir,
    )

    print(f"Report saved to: {html_path}")
    print(f"Linear R2: {lin_info['r2']:.4f}")
    print(f"Poly R2: {poly_info['r2']:.4f}")


if __name__ == "__main__":
    calculate_cranes_expanded()
