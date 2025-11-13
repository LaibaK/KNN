from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import export_graphviz
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import math


def load_data(realDataPath, fakeDataPath):
    # retrive data from both files 
    realDataFile = open(realDataPath, "r")
    fakeDataFile = open(fakeDataPath, "r")

    # create labels, 1 means real news, 0 means fake news
    realData = realDataFile.readlines()
    realData = [line.strip() for line in realData]
    realLabels = [1] * len(realData)
    fakeData = fakeDataFile.readlines()
    fakeData = [line.strip() for line in fakeData]
    fakeLabels = [0] * len(fakeData)

    #gather data and labels from both files
    data = realData + fakeData
    labels = realLabels + fakeLabels

    # turn data into an array
    vectorizer = CountVectorizer()
    # rows are headlines, columns are counts for each word 
    x = vectorizer.fit_transform(data)
    # feature names (words)
    feature_name = vectorizer.get_feature_names_out()

    
    # split to 70% training and 30% testing/validation
    train_data, test_valid_data, train_label, test_valid_label = train_test_split(x, labels, test_size=0.3, train_size=0.7)

    # split the test_valid_data to 50% testing and 50% validation
    test_data, valid_data, test_label, valid_label = train_test_split(test_valid_data, test_valid_label, test_size=0.5)


    return train_data, test_data, valid_data, train_label, test_label, valid_label, feature_name

def select_model(train_data, train_label, valid_data, valid_label):
    # set up
    max_depths = [2, 4, 8, 16, 32]
    criteria = ['gini', 'entropy', 'log_loss']
    scores = {criterion: [] for criterion in criteria}  # initialize empty lists for each criterion

    for d in max_depths:
        for criterion in criteria:
            #train model
            tree = DecisionTreeClassifier(criterion=criterion, max_depth=d)
            tree.fit(train_data, train_label)

            # evaluate on validation set
            score = tree.score(valid_data, valid_label)
            scores[criterion].append(score)

            # print result
            print(f"{criterion}: score = {score}, depth = {d}")

    # plotting
    for criterion in criteria:
        plt.plot(max_depths, scores[criterion], label=criterion)

    plt.xlabel("Max Depth")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy vs. Max Depth")
    plt.legend()
    plt.grid(True)
    plt.show()

def draw_tree(train_data, train_label, feature_names):
    # The best model is a giniTree with depth = 25
    tree = DecisionTreeClassifier(criterion="gini", max_depth=32)
    fittedTree = tree.fit(train_data, train_label)

    export_graphviz(fittedTree, out_file="tree.dot", max_depth=2, feature_names= feature_names, class_names=["fake", "real"]) 

# HELPER FUNCTIONS

def entropyOfY(train_data, train_label):
    # H(Y) = - summation over Y (P(y)log_2(P(y) where Y = fake(0) or Y = real(1)

    real_labels = 0
    fake_labels  = 0
    total_labels = len(train_label)

    for i in train_label:
        if i == 1:
            real_labels += 1
        else:
            fake_labels += 1

    # compute P(Y = fake) and P(Y = real)
    fakeLabelProb = fake_labels / total_labels
    realLabelProb = real_labels / total_labels

    # summation
    logFake = math.log(fakeLabelProb, 2)
    logReal = math.log(realLabelProb, 2)
    entropyOfYValue = -( logFake * fakeLabelProb) - (logReal * realLabelProb)

    return entropyOfYValue

def entropyOfYGivenX(train_data, train_label, keyword):
    # Y is {real, fake} and X is {keyword present, absent}
    # H(Y|X) = - summation over X | summation over Y (p(x,y)log_2(P(y|x)))

    #index of key word 
    keyword_index = feature_name.tolist().index(keyword)  

    # train_data[i, j] shows the number of times jth keyword appeared in the ith headline
    totalLabels = len(train_label)

    # count of news where keyword is present/abset, and is real/fake
    realHeadline_keywordPresent_count = 0 
    fakeHeadline_keywordPresent_count = 0
    realHeadline_keywordAbsent_count = 0
    fakeHeadline_keywordAbsent_count = 0

    for index in range(totalLabels):
        if train_data[index, keyword_index] != 0: # if keyword is present in the sentence
            if train_label[index] == 1: 
                realHeadline_keywordPresent_count += 1
            else:                       
                fakeHeadline_keywordPresent_count += 1
        
        else: # else keyword is not present in sentence 
            if train_label[index] == 1:
                realHeadline_keywordAbsent_count += 1
            else:
                fakeHeadline_keywordAbsent_count += 1

    # compute P(Y, X) 
    prob_fake_and_keyword = fakeHeadline_keywordPresent_count / totalLabels
    prob_real_and_keyword = realHeadline_keywordPresent_count / totalLabels
    prob_fake_noKeyword = fakeHeadline_keywordAbsent_count / totalLabels
    prob_real_noKeyword  = realHeadline_keywordAbsent_count/ totalLabels


    # compute P(keyword)
    prob_keyword = (realHeadline_keywordPresent_count + fakeHeadline_keywordPresent_count) / totalLabels
    # compute P(no keyword)
    prob_noKeyword = (realHeadline_keywordAbsent_count + fakeHeadline_keywordAbsent_count) / totalLabels


    # compute P(Y|X)
    prob_fakeHeadline_keyword = prob_fake_and_keyword / prob_keyword
    prob_realHeadline_keyword = prob_real_and_keyword / prob_keyword
    prob_fakeHeadline_noKeyword = prob_fake_noKeyword  / prob_noKeyword
    prob_realHeadline_noKeyword = prob_real_noKeyword  / prob_noKeyword


    # log of P(Y|X)
    prob_fakeHeadline_keyword_log = math.log(prob_fakeHeadline_keyword, 2)
    prob_realHeadline_keyword_log = math.log(prob_realHeadline_keyword, 2)
    prob_fakeHeadline_noKeyword_log = math.log(prob_fakeHeadline_noKeyword, 2)
    prob_realHeadline_noKeyword_log = math.log(prob_realHeadline_noKeyword, 2)

    entropyOfYGivenXValue = -(prob_fakeHeadline_keyword_log * prob_fake_and_keyword) - (prob_realHeadline_keyword_log * prob_real_and_keyword) - (prob_fakeHeadline_noKeyword_log * prob_fake_noKeyword ) - (prob_realHeadline_noKeyword_log * prob_real_noKeyword)

    return entropyOfYGivenXValue


def compute_information_gain(train_data, train_label, keyword):

    # recall IG(Y|X) = H(Y) - H(Y|X)
    HY = entropyOfY(train_data, train_label) 
    HYX = entropyOfYGivenX(train_data, train_label, keyword)
    informationGain = HY - HYX
    print(f"IG(Y|X):{informationGain} for the word, {keyword}") 

        

if __name__ == "__main__" : 
    train_data, test_data, valid_data, train_label, test_label, valid_label, feature_name = load_data("clean_fake.txt", "clean_real.txt")

    select_model(train_data, train_label, valid_data, valid_label)

    draw_tree(train_data, train_label, feature_name)

    keywords = ["the", "trumps", "republican", "hillary", "donald", "obama"]

    for word in keywords: 
        compute_information_gain(train_data, train_label, word)