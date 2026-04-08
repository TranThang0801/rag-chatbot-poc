# -*- coding: utf-8 -*-

import pandas as pd
# # Preprocess CSV to replace ';' with ',' or ensure compatibility
# df = pd.read_csv("nQnA.csv", sep=';')
# temp_path = "nQnA_processed.csv"
# df.to_csv(temp_path, index=False)

# from dotenv import load_dotenv
# import os

# # Load .env file
# load_dotenv()

from deepeval.dataset import EvaluationDataset

dataset = EvaluationDataset()

# Add as test cases
dataset.add_test_cases_from_csv_file(
    file_path="nQnA_processed.csv",
    input_col_name="Questions",
    actual_output_col_name="ActualResult",
    expected_output_col_name="ExpectAnswers"
    # context_col_name="context",
    # context_col_delimiter= ";",
    # retrieval_context_col_name="retrieval_context",
    # retrieval_context_col_delimiter= ";"pip
)

import pytest
import deepeval
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric, AnswerRelevancyMetric

test_cases = dataset.test_cases

@pytest.mark.parametrize(
    "test_case",
    test_cases,
)
def test_customer_chatbot(test_case: LLMTestCase):
    hallucination_metric = HallucinationMetric(threshold=0.3)
    answer_relevancy_metric = AnswerRelevancyMetric(threshold=0.7)
    assert_test(test_case, [hallucination_metric, answer_relevancy_metric])


@deepeval.on_test_run_end
def function_to_be_called_after_test_run():
    print("Test finished!")