from .logistic_regression import train as train_lr,   MODEL_NAME as LR_NAME
from .svm                  import train as train_svm,  MODEL_NAME as SVM_NAME
from .random_forest        import train as train_rf,   MODEL_NAME as RF_NAME
from .xgboost_model        import train as train_xgb,  MODEL_NAME as XGB_NAME
from .lightgbm_model       import train as train_lgbm, MODEL_NAME as LGBM_NAME
from .dnn_model            import train as train_dnn,  MODEL_NAME as DNN_NAME

ALL_TRAINERS = [train_lr, train_svm, train_rf, train_xgb, train_lgbm, train_dnn]