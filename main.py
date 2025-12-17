import numpy as np
import joblib
import pandas as pd
from data_processor import SingleSensorDataProcessor
from model import SingleSensorClassifier
from config import Config


def main():
    try:
        processor = SingleSensorDataProcessor()

        print("Загрузка данных")
        df_raw = processor.load_and_preprocess(Config.DATA_FILE)

        if df_raw is None or len(df_raw) == 0:
            print("Нет данных для обучения")
            return

        print("Создание непрерывного временного ряда")
        df_continuous = processor.create_continuous_timeline(df_raw)

        if df_continuous is None or len(df_continuous) == 0:
            print("Не удалось создать временной ряд")
            return

        df_continuous.to_csv('continuous_timeline.csv', index=False)

        print("Подготовка данных для обучения")
        result = processor.prepare_training_data(df_continuous)

        if result is None:
            print("Не удалось подготовить данные")
            return

        (X_train, y_train, y_train_onehot,
         X_test, y_test, y_test_onehot,
         feature_columns, n_classes) = result

        classifier = SingleSensorClassifier(
            input_shape=(X_train.shape[1],),
            n_classes=n_classes
        )
        classifier.build_model()

        print("Обучение")
        classifier.train(
            X_train, y_train_onehot,
            X_test, y_test_onehot
        )
        classifier.save_model()
        processor.save_preprocessors()
        return classifier, processor

    except Exception as e:
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    classifier, processor = main()