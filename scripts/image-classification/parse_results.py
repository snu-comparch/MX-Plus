import os
import json

def extract_accuracy(filename):
    if not os.path.isfile(filename):
        return 0.0
    with open(filename, "r") as f:
        data = json.load(f)
    
    return data["eval_accuracy"] * 100

if __name__ == '__main__':
    for model in ["facebook/deit-tiny-patch16-224", "facebook/deit-small-patch16-224", "microsoft/resnet-18", "microsoft/resnet-34"]:
        for scheme in ["base", "mxfp4", "mxfp4_plus"]:
            accuracy = extract_accuracy(f"out/{model}/inference/{scheme}/eval_results.json")
            print(f"{accuracy: .2f}", end=' ')
        for epoch in [2]:
            for scheme in ["mxfp4", "mxfp4_plus"]:
                accuracy = extract_accuracy(f"out/{model}/finetune_epochs_{epoch}/{scheme}/eval_results.json")
                print(f"{accuracy: .2f}", end=' ')

        print()
    print()      
