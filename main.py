import argparse
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def main():
    parser = argparse.ArgumentParser(description='MNIST Digit Recognition')
    parser.add_argument('--model', type=str, choices=['svm', 'rf', 'cnn', 'all'], 
                       default='cnn', help='Model to train')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate the model')
    parser.add_argument('--demo', action='store_true', help='Run demo with custom digits')
    
    args = parser.parse_args()
    
    print("MNIST Digit Recognition Project")
    print(f"Selected model: {args.model}")
    
    if args.train:
        print("Training mode selected...")
        # Training logic will be added
        pass
    
    if args.evaluate:
        print("Evaluation mode selected...")
        # Evaluation logic will be added
        pass

if __name__ == "__main__":
    main()