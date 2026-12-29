import numpy as np
import pandas as pd

def explain_customer(row: pd.DataFrame, preprocessor, rf_model, max_features=10):
    """Customer-level SHAP for the Random Forest; global importance fallback if SHAP fails."""
    transformed = preprocessor.transform(row)
    names = preprocessor.get_feature_names_out()
    try:
        import shap
        dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
        explainer = shap.TreeExplainer(rf_model)
        values = explainer.shap_values(dense)
        if isinstance(values, list):
            vals = np.asarray(values[1])[0]
        else:
            vals = np.asarray(values)
            if vals.ndim == 3:
                vals = vals[0, :, 1]
            elif vals.ndim == 2:
                vals = vals[0]
        out = pd.DataFrame({"Feature": names, "Contribution": vals})
        out["Absolute_Contribution"] = out["Contribution"].abs()
        return out.sort_values("Absolute_Contribution", ascending=False).head(max_features), "SHAP (Random Forest)"
    except Exception:
        importance = getattr(rf_model, "feature_importances_", None)
        if importance is None or len(importance) != len(names):
            return pd.DataFrame(columns=["Feature", "Contribution", "Absolute_Contribution"]), "Unavailable"
        out = pd.DataFrame({"Feature": names, "Contribution": importance})
        out["Absolute_Contribution"] = out["Contribution"].abs()
        return out.sort_values("Absolute_Contribution", ascending=False).head(max_features), "Global Random Forest importance (fallback)"
