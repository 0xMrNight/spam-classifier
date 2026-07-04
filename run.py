from utils import clean_text, predict_spam

if __name__ == "__main__":
    test_email = input("Text: ").strip()
    
    result, confidence, prob_dict = predict_spam(test_email)
    clean_text(test_email)
    
    print(f"\nPrediction : {result} (Confidence:", end=' ')
    if result == 'Spam':
        print(f"{prob_dict['Spam']:.2%})")
    else:
        print(f"{prob_dict['Ham']:.2%})")