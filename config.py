import os

EXPERIMENT_CONFIG = {
    'graph_name': 'facebook',
    'removal_budget_ratio': 0.2,
    'num_experiments': 10,
    'max_iteration_rounds': 50,
    'enable_rl_training': True,
    'save_rl_models': True,
    'top_k': 10,
    'budget_config': {
        'strategy': 'dynamic',
        'high_effect_threshold': 50,
        'medium_effect_threshold': 20,
        'low_effect_threshold': 5,
        'high_multiplier': 1.5,
        'medium_multiplier': 1.2,
        'low_multiplier': 1.0,
        'poor_multiplier': 0.5,
    },
}

PREPROCESSING_CONFIG = {
    'enable_fusion': True,
    'fusion_ratio': 0.25,
    'target_communities': 20,
}

FUSION_CONFIG = {
    'alpha': 1.5,
    'gamma': 0.5,
    'core_ratio': 0.4,
}

VISUALIZATION_CONFIG = {
    'figure_size': (20, 20),
    'label_ratio': 0.1,
    'min_label_distance': 0.08,
    'node_size': 50,
}

LLM_CONFIG = {
    'api_key': os.getenv("DASHSCOPE_API_KEY", ""),
    'model_name': 'qwen-vl-max',
    'max_retries': 3,
    'retry_delay': 2,
    'enable_rl': True,
    'rl_config': {
        'loss_type': 'smooth_l1',
        'state_dim': 6,
        'hidden_dim': 64,
        'learning_rate': 0.0005,
        'batch_size': 64,
        'buffer_size': 10000,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_min': 0.05,
        'epsilon_decay': 0.9995,
        'target_update_freq': 50,
        'model_save_frequency': 1,
    },
}

RL_TRAINING_CONFIG = LLM_CONFIG['rl_config']

PATH_CONFIG = {
    'output_dir': 'New_graph_images_nd/',
    'results_dir': 'results/',
    'data_dir': 'data/',
    'models_dir': 'models/',
    'logs_dir': 'logs/',
    'zoomed_dir': 'zoomed_images/',
}
