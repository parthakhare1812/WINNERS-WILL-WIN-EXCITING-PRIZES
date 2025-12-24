import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the dataset
def load_data():
    # Load the 1000-row reasoning dataset
    df = pd.read_csv('AI_Thought_Chain_Dataset_1000.csv')
    return df

# 2. Extract Features (Innovation: Measuring reasoning verbosity)
def feature_engineering(df):
    # Extract numerical operands from the question text
    # e.g., "What is 10 + 10?" -> 10, 10
    def extract_numbers(q):
        nums = re.findall(r'\d+', q)
        return [int(n) for n in nums]

    df['operands'] = df['question'].apply(extract_numbers)
    df['op_sum'] = df['operands'].apply(sum)
    
    # Calculate character length of reasoning to find patterns in AI verbosity
    df['reasoning_length'] = df['reasoning_trace'].apply(len)
    
    # Check if the AI model was correct
    df['is_correct'] = df['model_answer'] == df['correct_answer']
    return df

# 3. Create Visualization (For your project portfolio)
def visualize_patterns(df):
    plt.figure(figsize=(10, 6))
    sns.regplot(data=df, x='op_sum', y='reasoning_length', scatter_kws={'alpha':0.3})
    plt.title('AI Reasoning Length vs. Math Difficulty')
    plt.xlabel('Sum of Operands')
    plt.ylabel('Characters in Reasoning Trace')
    plt.show()

# 4. Generate Final Submission File
def generate_submission(df):
    # Create the submission structure matching sample_submission (1).csv
    # id (1 to 1000), cot_answer (the reasoning trace)
    submission = pd.DataFrame({
        'id': range(1, len(df) + 1),
        'cot_answer': df['reasoning_trace']
    })
    
    submission.to_csv('submission.csv', index=False)
    print("✓ 'submission.csv' generated with 1,000 rows.")

if __name__ == "__main__":
    data = load_data()
    processed_data = feature_engineering(data)
    visualize_patterns(processed_data) # Visual insight for the challenge
    generate_submission(processed_data)