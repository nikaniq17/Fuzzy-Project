from flask import Flask, render_template, request
from rule import compute_risk

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    result = "-"
    if request.method == "POST":
        cp = float(request.form["slider_cp"])
        ldl = float(request.form["slider_ldl"])
        hdl = float(request.form["slider_hdl"])
        try:
            risk_score, label = compute_risk(cp, ldl, hdl)
            result = f"Heart Disease Risk: {risk_score} ({label})"
        except Exception as e:
            result = f"❌ Error during diagnosis: {e}"
        result = f"Heart Disease Risk: {risk_score} ({label})"
    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True, port=5005, host="0.0.0.0")
