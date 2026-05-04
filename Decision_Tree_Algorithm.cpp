#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <set>
#include <map>
#include <cmath>
#include <algorithm>
#include <utility>
#include <numeric>
#include <random>
using namespace std;


class Node {
    public:
        int feature = -1;
        double threshold = 0;
        Node* left;
        Node* right;
        string label = "";
        bool is_leaf = false;
        
};


double entropy(vector<string>& y);
double info_gain(vector<string>& y, vector<string>& y_left, vector<string>& y_right);
pair<int,double> best_split(vector<vector<double>>& X, vector<string>& y);
string find_magoraty(vector<string>& y);
pair<vector<vector<double>>, vector<string>> load_data(string filename);
void train_test_split(vector<vector<double>>& X, vector<string>& y,
                      vector<vector<double>>& X_train, vector<string>& y_train,
                      vector<vector<double>>& X_test,  vector<string>& y_test,
                      double test_size = 0.2);
vector<vector<double>> split(vector<vector<double>> X, int start_row, int end_row, int start_col, int end_col );
Node* build_tree(vector<vector<double>>& X, vector<string>& y, int depth = 0, int max_depth = 10, int min_samples = 2);
string predict_one(Node* node, vector<double> x);
vector<string> predict(Node* tree, vector<vector<double>>& X);
double accuracy(vector<string>& y_true, vector<string>& y_pred);
void save_tree(Node* node, ofstream& file);
Node* load_tree(ifstream& file);
double calculate_bmi(double weight_kg, double height_cm);
vector<double> get_patient_input();
void diagnose(Node* tree);


int main(){
    cout << "Loading data..." << endl;
    pair<vector<vector<double>>, vector<string>> data = load_data("diabetes.csv");
    vector<vector<double>> X = data.first;
    vector<string> y = data.second;
    vector<vector<double>> X_train, X_test;
    vector<string> y_train, y_test;
    train_test_split(X, y, X_train, y_train, X_test, y_test, 0.2);

    cout << "Training decision tree..." << endl;
    Node* tree = build_tree(X_train, y_train, 0, 10, 5);
    cout << "Training complete!" << endl;

    ofstream out("model.txt");
    save_tree(tree, out);
    out.close();
    cout << "Model saved!" << endl;

    ifstream in("model.txt");
    Node* loaded_tree = load_tree(in);
    in.close();
    cout << "Model loaded!" << endl;

    cout << "Making predictions..." << endl;
    vector<string> y_pred = predict(loaded_tree, X_test);

    double acc = accuracy(y_test, y_pred);
    cout << "Accuracy: " << acc * 100 << "%" << endl;

    diagnose(loaded_tree);
    return 0;
}

pair<vector<vector<double>>, vector<string>> load_data(string filename) {
    vector<vector<double>> X;
    vector<string> y;
    
    ifstream file(filename);
    string line;

    getline(file, line); // skip header

    while (getline(file, line)) {
        if (line.empty()) continue;

        vector<double> row;
        stringstream ss(line);
        string val;
        vector<string> tokens;

        while (getline(ss, val, ',')) {
            tokens.push_back(val);
        }

        if (tokens.size() < 2) continue;

        for (int i = 0; i < tokens.size() - 1; i++) {
            // ✅ encode smoking_history (column index 4)
            if (i == 4) {
                if      (tokens[i] == "never")       row.push_back(0);
                else if (tokens[i] == "former")      row.push_back(1);
                else if (tokens[i] == "current")     row.push_back(2);
                else if (tokens[i] == "ever")        row.push_back(3);
                else if (tokens[i] == "not current") row.push_back(4);
                else                                 row.push_back(5); // No Info
            }
            // ✅ encode gender (column index 0)
            else if (i == 0) {
                if      (tokens[i] == "Male")   row.push_back(1);
                else if (tokens[i] == "Female") row.push_back(0);
                else                            row.push_back(2); // Other
            }
            else {
                row.push_back(stod(tokens[i]));
            }
        }

        X.push_back(row);
        y.push_back(tokens.back());
    }

    return make_pair(X, y);
}


void train_test_split(vector<vector<double>>& X, vector<string>& y,
                      vector<vector<double>>& X_train, vector<string>& y_train,
                      vector<vector<double>>& X_test,  vector<string>& y_test,
                      double test_size) {

    // shuffle indices
    vector<int> indices(X.size());
    iota(indices.begin(), indices.end(), 0);
    shuffle(indices.begin(), indices.end(), mt19937{42}); 

    int test_count = (int)(X.size() * test_size);

    for (int i = 0; i < indices.size(); i++) {
        if (i < test_count) {
            X_test.push_back(X[indices[i]]);
            y_test.push_back(y[indices[i]]);
        } else {
            X_train.push_back(X[indices[i]]);
            y_train.push_back(y[indices[i]]);
        }
    }
}

double entropy(vector<string>& y) {
    vector<int> counts;
    double h = 0.0;
    int total = y.size();
    set<string> unique_labels(y.begin(), y.end());


    for (string lbl:unique_labels){
        int count_num = count(y.begin(), y.end(), lbl);
        double p = (double)count_num / total;
        if (p > 0) h -= p * log2(p);
    }

    

    return h;
}

double info_gain(vector<string>& y, vector<string>& y_left, vector<string>& y_right){
    double before = entropy(y);
    int n = y.size();
    double left = ((double) y_left.size() / n) * entropy(y_left);
    double right =  ((double) y_right.size() / n) * entropy(y_right);
    double after = left + right;
    
    return before - after;
}

pair<int,double> best_split(vector<vector<double>>& X, vector<string>& y) {
    double best_gain = -1;
    int best_feature = -1;
    double best_threshold = -1;
    vector<vector<double>> left_X, right_X;
    vector<string> left_y,right_y;


    for (int feature = 0; feature < X[0].size(); feature++) {
        set<double> thresholds;
        for (int row = 0; row < X.size(); row++) {
            thresholds.insert(X[row][feature]);
        }

        for (double threshold:thresholds) {
            left_y.clear();   // ✅ add this
            right_y.clear();  // ✅ add this

            for (int i = 0; i < X.size(); i++) {
                if (X[i][feature] > threshold) {
                    left_X.push_back(X[i]);
                    left_y.push_back(y[i]);
                }
                else {
                    right_X.push_back(X[i]);
                    right_y.push_back(y[i]);
                }
            }

            double gain = info_gain(y, left_y, right_y);

            if (gain > best_gain){
                best_gain = gain;
                best_feature = feature;
                best_threshold = threshold;
            }
        }
    }

    return make_pair(best_feature, best_threshold);
}


string find_magoraty(vector<string>& y){
    map<string, int> counts;
    for (string lbl: y) {
        counts[lbl]++;
    }

    string final_label = "";
    int best = 0; 

    for (auto x: counts) {
        if (x.second > best) {
            best = x.second;
            final_label = x.first;
        }
    }
    return final_label;
}

Node* build_tree(vector<vector<double>>& X, vector<string>& y, int depth, int max_depth, int min_samples) {
    Node* node = new Node();
    vector<vector<double>> left_X, right_X;
    vector<string> left_y,right_y;



    set<string> label(y.begin(), y.end());
    if (label.size() == 1) {
        node->is_leaf = true;
        node->label = *label.begin();
        return node;
    }

    if (depth >= max_depth || y.size() < min_samples) {
        node->is_leaf = true;
        node->label = find_magoraty(y);
        return node;
    } 

    auto getting_best_split = best_split(X,y);
    int feature = getting_best_split.first;
    double threshold = getting_best_split.second;

    if (feature == -1) {
        node->is_leaf = true;
        node->label = find_magoraty(y);
        return node;
    }

    for (int i = 0; i < X.size(); i++) {
        if (X[i][feature] > threshold) {
            left_X.push_back(X[i]);
            left_y.push_back(y[i]);
        }
        else {
            right_X.push_back(X[i]);
            right_y.push_back(y[i]);
        }
    }

            node->feature = feature;
            node->threshold = threshold;

            node->left = build_tree(left_X, left_y, depth + 1, max_depth, min_samples);
            node->right = build_tree(right_X, right_y, depth + 1, max_depth, min_samples);

            return node;
}



string predict_one(Node* node, vector<double> x) {
    if(node->is_leaf == true) return node->label;
    if(x[node->feature] > node->threshold) return predict_one(node->left, x);
    else return predict_one(node->right, x);
    
} 

vector<string> predict(Node* tree, vector<vector<double>>& X) {
    vector<string> predictions;

    for (int i = 0; i < X.size(); i++) predictions.push_back(predict_one(tree, X[i]));
    return predictions;
}

double accuracy(vector<string>& y_true, vector<string>& y_pred) {
    int correct = 0;
    for (int i = 0; i < y_pred.size(); i++) {
        if (y_pred[i] == y_true[i]) correct++;
    }
    double accuracy = (double) correct / y_true.size();
    return accuracy;

} 





void save_tree(Node* node, ofstream& file) {
    if (node == nullptr) {
        file << "NULL\n";
        return;
    }
    if (node->is_leaf) {
        file << "LEAF " << node->label << "\n";
        return;
    }
    file << "NODE " << node->feature << " " << node->threshold << "\n";
    save_tree(node->left, file);
    save_tree(node->right, file);
}

Node* load_tree(ifstream& file) {
    string line;
    if (!getline(file, line)) return nullptr;

    if (line == "NULL") return nullptr;

    Node* node = new Node();

    if (line.substr(0, 4) == "LEAF") {
        node->is_leaf = true;
        node->label = line.substr(5);
        return node;
    }

    // NODE
    stringstream ss(line.substr(5));
    ss >> node->feature >> node->threshold;
    node->left  = load_tree(file);
    node->right = load_tree(file);
    return node;
}

double calculate_bmi(double weight_kg, double height_cm) {
    // Convert cm to meters
    double height_m = height_cm / 100.0;
    
    if (height_m <= 0) return 0; // Prevent division by zero
    
    return weight_kg / (height_m * height_m);
}

vector<double> get_patient_input() {
    vector<double> patient;
    double val;
    double hieght;
    double weight;

    cout << "Enter Gender (1=Male, 0=Female): ";
    cin >> val; patient.push_back(val);

    cout << "Enter Age: ";
    cin >> val; patient.push_back(val);

    cout << "Do you have Hypertension? (1=Yes, 0=No): ";
    cin >> val; patient.push_back(val);

    cout << "Do you have Heart Disease? (1=Yes, 0=No): ";
    cin >> val; patient.push_back(val);

    cout << "Smoking History (0=Never, 1=Former, 2=Current, 3=Ever, 4=Not Current): ";
    cin >> val; patient.push_back(val);

    cout << "Enter your height (cm): ";
    cin >> hieght;
    cout << "Enter your weight (kg): ";
    cin >> weight; 

    patient.push_back(calculate_bmi(weight, hieght));


    cout << "Enter HbA1c Level (e.g. 6.5): ";
    cin >> val; patient.push_back(val);

    cout << "Enter Blood Glucose Level (mg/dL): ";
    cin >> val; patient.push_back(val);

    return patient;
}


void diagnose(Node* tree) {
    char again = 'y';
    while (again == 'y' || again == 'Y') {
        cout << "\n--- Patient Diagnosis ---" << endl;
        vector<double> patient = get_patient_input();
        string result = predict_one(tree, patient);

        cout << "\n--- Result ---" << endl;
        if (result == "1")
            cout << "⚠ Diabetes DETECTED. Please consult a doctor immediately." << endl;
        else
            cout << "✓ No Diabetes detected." << endl;

        cout << "\nDiagnose another patient? (y/n): ";
        cin >> again;
    }
}