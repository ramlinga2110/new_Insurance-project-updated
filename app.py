from flask import Flask, request, render_template
from model import hc, X_final, lr, rf

app = Flask(__name__)

# ---------- ROUTE 1 ----------
@app.route('/')
def index():
    return render_template(
        "index.html",
        ids=hc["ID"].tolist()
    )

# ---------- ROUTE 2 ----------
@app.route('/predict', methods=['POST'])
def predict():
    id_value = int(request.form['id'])

    # Original data row
    row_original = hc.loc[id_value]

    # Model input row
    row_model = X_final.loc[id_value:id_value]

    # Predictions (RAW values)
    lr_pred = lr.predict(row_model)[0]
    rf_pred = rf.predict(row_model)[0]

    # Result dictionary (NO formatting, NO rounding)
    result = {
        "ID": id_value,
        "Age": row_original["age"],
        "BMI": row_original["bmi"],
        "Sex": row_original["sex"],
        "Smoker": row_original["smoker"],
        "Children": row_original["children"],
        "Region": row_original["region"],
        "Actual Charges": row_original["charges"],
        "Linear Regression Prediction": lr_pred,
        "Random Forest Prediction": rf_pred
    }

    return render_template(
        "index.html",
        result=result,
        ids=hc["ID"].tolist()
    )

# ---------- START SERVER ----------
if __name__ == "__main__":
    app.run()
