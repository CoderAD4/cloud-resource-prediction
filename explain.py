import shap
from lime.lime_tabular import LimeTabularExplainer

def shap_explain(model, X):
    explainer = shap.Explainer(model, X[:100])
    shap_values = explainer(X[:50])
    return shap_values

def lime_explain(model, X):
    explainer = LimeTabularExplainer(
        X.reshape(X.shape[0], -1),
        mode="regression"
    )

    exp = explainer.explain_instance(
        X[0].flatten(),
        lambda x: model.predict(x.reshape((-1, X.shape[1], X.shape[2]))),
        num_features=5
    )

    return exp.as_list()