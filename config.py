import os


class Config:
    DATA_FILE = 'sensor_events.csv'
    MODEL_FILE = 'sensor_classifier_model.h5'
    #MODEL_FILE = 'sensor_classifier_model10.h5'
    SCALER_FILE = 'scaler.pkl'
    ENCODER_FILE = 'encoder.pkl'
    FEATURES_FILE = 'features.pkl'

    TIME_RESOLUTION = '10min'
    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    BATCH_SIZE = 32
    EPOCHS = 5
    LEARNING_RATE = 0.001
    DROPOUT_RATE = 0.3

    ENCODING = 'utf-8'