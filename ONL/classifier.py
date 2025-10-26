import joblib
import logging

logger = logging.getLogger(__name__)


class TextClassifier:
    def __init__(self, model_path="svm_clf.pkl", vectorizer_path="tfidf_vectorizer.pkl"):
        try:
            self.model = joblib.load(model_path)
        except Exception as e:
            logger.exception('Не удалось загрузить модель %s: %s', model_path, e)
            raise RuntimeError(f'Не удалось загрузить модель: {model_path}')

        try:
            self.vectorizer = joblib.load(vectorizer_path)
        except Exception as e:
            logger.exception('Не удалось загрузить векторизатор %s: %s', vectorizer_path, e)
            raise RuntimeError(f'Не удалось загрузить векторизатор: {vectorizer_path}')

        self.label_map = {'neg': 0, 'pos': 1}
        self.rev_label_map = {v: k for k, v in self.label_map.items()}

    def _map_label(self, label):
        if isinstance(label, str):
            if label in self.label_map:
                return self.label_map[label]
            try:
                return int(label)
            except Exception:
                return None
        elif isinstance(label, (int, float)):
            return int(label)
        return None

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        X = self.vectorizer.transform(texts)
        pred_labels = self.model.predict(X)
        return [self._map_label(label) for label in pred_labels]
