"""
Bayes-Adaptive LLM configuration skeleton.
This mirrors the structure of `baselines/TRIP/config.py` so we can plug in
Bayesian preference search and DPO/MCTS training without refactoring other code.
"""

from config.config import ModelConfig
from config.constants import rec_special_tokens_dict, neg_special_tokens_dict, es_special_tokens_dict, \
    pg_special_tokens_dict


class BayesAdaptiveConfig(ModelConfig):
    """
    Base config for the Bayes-Adaptive LLM pipeline.
    """

    # backbone
    tokenizer = "roberta-large"
    plm = "roberta-large"
    lm_size = 1024
    combined_action = True
    dropout = 0.1

    def __init__(self, params):
        super().__init__()
        for k, v in params.items():
            setattr(self, k, v)


class BayesAdaptiveConfigForRecommendation(BayesAdaptiveConfig):
    combined_action = False
    special_tokens_dict = rec_special_tokens_dict
    # recommendation: predict goal only
    n_goals = 14
    n_topics = 1


class BayesAdaptiveConfigForNegotiation(BayesAdaptiveConfig):
    epsilon = 1.0
    num_mcts_sims = 20
    max_realizations = 3
    max_turns = 12
    n_topics = 5
    combined_action = False
    prompt = """
    You are an expert in price bargain.
    Now give you a conversation history between a buyer and a seller, you need to infer the mental states
    and future actions of the seller.
    """
    cot_prompt = """
    The following is the conversation history: {}
    Question: What are the mental states and future actions of the seller.? Answer:
    """


class BayesAdaptiveConfigForEmotionalSupport(BayesAdaptiveConfig):
    combined_action = False
    special_tokens_dict = es_special_tokens_dict
    n_goals = 14
    n_topics = 1


class BayesAdaptiveConfigForPersuation(BayesAdaptiveConfig):
    # MCTS loop for preference pair generation
    epsilon = 1.0
    num_mcts_sims = 20
    max_realizations = 3
    max_turns = 12
    combined_action = False

    prompt = """
    You are an expert in charity donation persuation.
    Now give you a conversation history between a persuader and a persuadee, you need to infer the mental states
    and future actions of the persuadee.
    """
    cot_prompt = """
    The following is the conversation history: {}
    Question: What are the mental states and future actions of the persuadee.? Answer:
    """
    pass
