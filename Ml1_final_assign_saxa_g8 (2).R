#Final Assignment 
#logistic Regression, decision tree, ensembled 
#Vahid Dabbaghi Sadr, Darril Kuo, Elias Carson, kayla Deehan

#SAXA
#Group 8

### Set up ----

# load libraries
library(tidyverse)

library(caret) # for model training

library(GGally)# for visualizing and exploring relationships between variables

library(broom)#convert outputs into tidy data frames

library(car) # Variance inflation factor

library(readxl) # read excel files

library(pROC) #Sampling-over and under, ROC and AUC curve

library(margins) # for marginal effects

library(ggcorrplot)#for visualizing correlation matrix

library(rpart)# for recursive partitioning in decision tree model 

library(rpart.plot) # for decision tree visualization

library(MASS) # for performing stepwise selection

library(randomForest) # for regression and classification using Forest tree


# set a random seed for reproducibility
set.seed(385)

##Employee data load:
employees = read_excel("data-raw/Employee_Data_project.xlsx")

##first glance at the data set structure:
str(employees) 

##glance at data summary:
summary(employees)

## check for missing values:
employees %>% summarize(
  across(everything(),function(x) sum(is.na(x))) # note use of lambda function
)                                                # the output indicates no missing values
#Implication: no drop or imputation needed at this point

# check if NA is read as character as opposed to missing values:

unique(employees$EnvironmentSatisfaction) #shows there is NA
unique(employees$JobSatisfaction)         #Shows there is NA

sum(is.na(employees$EnvironmentSatisfaction)) #returns '0' NAs
sum(is.na(employees$JobSatisfaction))         # returns '0'NAs

## conclusion from above: missing values('NA')are stored as character strings rather than true missing
## steps to fix:
# we suspect that can be the case for all charachter/categorical variables in the data set;
#therefore, we convert all string NAs in those columns to missing values: 
employees = employees %>% 
  mutate(across(where(is.character), ~na_if(.,"NA")))

#verify conversion:
sapply(employees, function(x) sum(is.na(x))) # count missing values for each character colums
# note the use of lambda function

# next we count the total number of rows with missing values:
rows_NA = employees %>% 
  filter(is.na(NumCompaniesWorked)|
           is.na(TotalWorkingYears)|
           is.na(EnvironmentSatisfaction)|
           is.na(JobSatisfaction)) %>% 
  nrow()

#display the number f rows with NA:
rows_NA #73 observations have a missing value in total
# this is 1.66% of the data and is negligible 


# filter the rows with missing values and create an updated data set:
employees = employees %>% 
  filter(!is.na(NumCompaniesWorked)&
           !is.na(TotalWorkingYears)&
           !is.na(EnvironmentSatisfaction)&
           !is.na(JobSatisfaction))

# check to see if 73 rows were dropped: 4410-73=4337
nrow(employees) # returns 4337

# check for missing values for the entire data set again:
employees %>% summarize(
  across(everything(), 
         function(x) sum(is.na(x))))

## back to exploring the categorical or character variables:
#starting with 'EnvironmentSatisfaction' and 'JobSatisFaction'
unique(employees$EnvironmentSatisfaction)
unique(employees$JobSatisfaction)

## Data pre-processing

# drop EmployeeID and StandarHours
employees = employees %>% dplyr::select(-EmployeeID, -StandardHours)

#transformed variables to numeric and categorical for the purpose of analysis
employees_updated = employees %>% 
  mutate(
    #variables below are converted to numeric values
    Education = as.numeric(Education),
    JobLevel = as.numeric(JobLevel),
    EnvironmentSatisfaction = as.numeric(EnvironmentSatisfaction),
    JobSatisfaction = as.numeric(JobSatisfaction),
    MaritalStatus=factor(MaritalStatus),
    NumCompaniesWorked = as.numeric(NumCompaniesWorked),
    TotalWorkingYears = as.numeric(TotalWorkingYears),
    #response variable is converted to a binary factor for use in train()
    Attrition = factor(Attrition, levels = c("No", "Yes"))
  )

## partitioning data to training,validation and test sets ##

### Step 1: Create a train/test split ----
test_idx =
  createDataPartition(
    employees_updated$Attrition,
    p = 0.3,
    list = FALSE
  )

#create test set
test_set = employees_updated[test_idx, ]

#create training set
training_set = employees_updated[-test_idx, ]

### Further Data Exploration ----
ggpairs(
  training_set,                           # Pass the full dataset
  aes(color = Attrition, alpha = 0.5)    # Aesthetic mappings
) +
  ggtitle("Pairs plots by Attrition")

 # pair plot shows imbalanced classes in 'Attrition'
# down sample the negative class
# create vector of indices to keep

keep_index = c(
  which(training_set$Attrition == "Yes"),
  which(training_set$Attrition == "No") %>% 
    sample(sum(training_set$Attrition == "Yes"))
)

table(training_set$Attrition[keep_index]) # balanced sample confirmed 

### model construction: logistic regression model

## build a "kitchen sink" model using train() and trainControl() from caret

#set up cross validation for train()
control_glm = trainControl(
  method = "cv",
  number = 10,
  classProbs = TRUE,
  summaryFunction = twoClassSummary
  )

# build/train model using balanced training set:
f1_train = train(
  Attrition ~ 
  #individual predictor
    YearsAtCompany + TotalWorkingYears + NumCompaniesWorked + 
    Education + MaritalStatus + Age + JobSatisfaction + EnvironmentSatisfaction + Income +
    
  #quadratic terms
    I(YearsAtCompany^2) + I(TotalWorkingYears^2) +
    
  # interaction terms
    EnvironmentSatisfaction * JobSatisfaction + Age:JobSatisfaction + Income:JobSatisfaction,
  data = training_set[keep_index, ],
  method = "glm",
  family = "binomial",
  trControl = control_glm,
  metric ="ROC"
)
  
# get cross validation results
f1_train$results

#get coefficients
summary(f1_train$finalModel)

# Create a tibble with actual and predicted values
roc_f1 = tibble(
  actual = training_set$Attrition,  # Actual values from the original dataset
  predicted = predict(f1_train, training_set, type = "prob")[ , "Yes"] # Predicted probabilities for "Yes"
) %>%
  roc(response = actual, predictor = predicted, levels = c("No", "Yes")) # Calculate ROC

# Plot the ROC curve
plot(roc_f1, main = "ROC Curve for Full Logistic Regression Model")

# get the auc values 
auc_value = auc(roc_f1)
print(paste("AUC:", round(auc_value, 4))) #AUC: 0.7488

# pass the trained model to stepwise selection to make the model more parsimonious 
# create the model object from the train() function
glm_model = f1_train$finalModel

# refit the whole model in order to do a stepwise selection in both directions
# Fit a full model
full_model = glm(
  Attrition ~ YearsAtCompany + TotalWorkingYears + NumCompaniesWorked + 
    Education + MaritalStatus + Age + JobSatisfaction + 
    EnvironmentSatisfaction + Income + 
    I(YearsAtCompany^2) + I(TotalWorkingYears^2) +
    EnvironmentSatisfaction * JobSatisfaction + 
    Age:JobSatisfaction + Income:JobSatisfaction,
  data = training_set[keep_index, ],
  family = "binomial"
)

# Perform stepwise selection
stepwise_model = stepAIC(
  full_model,
  direction = "both", # Options: "backward", "forward", "both"
  trace = TRUE        # Prints the steps taken during the process
)

summary(stepwise_model)

# calculate ROC
roc_stepwise_glm = tibble(
  actual = training_set$Attrition,  # Actual values from the original dataset
  predicted = predict(f1_train, training_set, type = "prob")[ , "Yes"] # Predicted probabilities for "Yes"
) %>%
  roc(response = actual, predictor = predicted, levels = c("No", "Yes"))

plot(roc_stepwise_glm, main = "ROC Curve for Stepwise Regression Model")

# get AUC
roc_stepwise_glm$auc #0.7488

## will use train() and controlTrain() from caret to perform 10 fold cross validation on
#stepwise_model
reduced_glm = formula(stepwise_model)
print(reduced_glm)

# Refit the reduced model with train()
f1_train_reduced = train(
  reduced_glm,                # Use the reduced formula
  data = training_set,            # Use the full training dataset
  method = "glm",                 # Logistic regression
  family = "binomial",            # Binary logistic regression
  trControl = control_glm,        # Cross-validation settings
  metric = "ROC"                  # Optimize for AUC
)

print(f1_train_reduced)

# View coefficients of the reduced model
summary(f1_train_reduced$finalModel)



# Predict probabilities for the full training set
roc_reduced_glm = roc(
  response = training_set$Attrition,                     # Actual values (target variable)
  predictor = predict(f1_train_reduced, training_set, type = "prob")[ , "Yes"], # Predicted probabilities for "Yes"
  levels = c("No", "Yes")                                # Specify levels explicitly
)

# Plot the ROC curve
plot(roc_reduced_glm, main = "ROC Curve for Cross-Validated Reduced Model")

# Print the AUC value
auc_reduced = auc(roc_reduced_glm)
print(paste("AUC:", round(auc_reduced, 4)))

# Predict class labels ("Yes" or "No")
test_predictions = predict(f1_train_reduced, newdata = test_set, type = "raw")

# Predict probabilities for the "Yes" class
test_probabilities = predict(f1_train_reduced, newdata = test_set, type = "prob")[ , "Yes"]

# Confusion Matrix
glm_confusion = confusionMatrix(test_predictions, test_set$Attrition, positive = "Yes")

glm_confusion


# Convert the confusion matrix table to a data frame
confusion_df = as.data.frame(as.table(glm_confusion$table))

# Create a heatmap for the confusion matrix
ggplot(confusion_df, aes(x = Prediction, y = Reference, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), color = "black", size = 6) +
  scale_fill_gradient(low = "blue", high = "red") +
  labs(
    title = "Confusion Matrix Heatmap, glm",
    x = "Predicted Class",
    y = "Actual Class",
    fill = "Frequency"
  ) +
  theme_minimal(base_size = 15)


# Generate ROC curve
roc_test = roc(
  response = test_set$Attrition,          # Actual labels
  predictor = test_probabilities,         # Predicted probabilities
  levels = c("No", "Yes")                 # Specify levels
)

# Plot the ROC curve
plot(roc_test, main = "ROC Curve for Test Set")

# Calculate and print the AUC
auc_test = auc(roc_test)
print(paste("Test Set AUC:", round(auc_test, 4)))

### Logictis regression finished ###

### Decision tree model construction and testing ###
stepwise_model_tree = train(
  Attrition ~ .,
  data = training_set[keep_index, ],
  method = "rpart",
  tuneGrid = expand.grid(cp = seq(0.001, 0.1, by = 0.01)),  # Tuning the complexity parameter (cp)
  trControl = trainControl(
    method = "cv", 
    classProbs = TRUE,  # Enable probability predictions
    summaryFunction = twoClassSummary  # Use twoClassSummary to compute AUC
  ),
  metric = "ROC" # "ROC" gives us AUC & silences warning about Accuracy
)

stepwise_model_tree$results # average across CV results for each tuning parameter

print(stepwise_model_tree$bestTune) # print chosen cp

stepwise_model_tree$resample # cross validation results for the chosen cp

important_vars = varImp(stepwise_model_tree)

important_vars # displaye significant vars

rpart.plot(stepwise_model_tree$finalModel) # print the tree

# prune the decision tree to lower complexity and increase interpretability
pruned_tree = prune(stepwise_model_tree$finalModel, cp = 0.01) # Use an optimal cp value
#print pruned tree
rpart.plot(pruned_tree) # we started from cp= 0.01 to obtain a readable decision tree plot

## deploy the trained model for testing

# Predict class labels for the test set
# Predict class labels using the caret-trained model
test_predictions_tree = predict(stepwise_model_tree, newdata = test_set, type = "raw")

# Predict probabilities for the test set
test_probabilities_tree = predict(stepwise_model_tree, newdata = test_set, type = "prob")

#confusion matrix for decision tree
# Generate the confusion matrix
# Generate the confusion matrix
confusion_matrix_tree = confusionMatrix(
  test_predictions_tree,             # Predicted class labels
  test_set$Attrition,           # Actual class labels
  positive = "Yes"              # Define the positive class
)

# Print the confusion matrix
print(confusion_matrix_tree)

# pass to ggplot for a better presentation
# Convert the confusion matrix table into a data frame
confusion_df_tree = as.data.frame(as.table(confusion_matrix_tree$table))

# Create the heatmap using the updated data frame
ggplot(confusion_df_tree, aes(x = Prediction, y = Reference, fill = Freq)) +
  geom_tile(color = "white") +  # White borders for tiles
  geom_text(aes(label = Freq), color = "black", size = 6) +  # Add frequency labels
  scale_fill_gradient(low = "blue", high = "red") +  # Gradient from blue to red
  labs(
    title = "Confusion Matrix Heatmap, tree",  # Heatmap title
    x = "Predicted Class",               # X-axis label
    y = "Actual Class",                  # Y-axis label
    fill = "Frequency"                   # Legend label
  ) +
  theme_minimal(base_size = 15) +  # Minimal theme with larger base font size
  theme(
    plot.title = element_text(hjust = 0.5, size = 18, face = "bold"),  # Center title
    axis.text = element_text(size = 12)  # Increase axis label font size
  )

# calculated ROC and then plot

roc_tree = roc(
  response = test_set$Attrition,                 # True labels
  predictor = predict(stepwise_model_tree,       # Predicted probabilities for "Yes"
                      test_set, 
                      type = "prob")[ , "Yes"],  
  levels = c("No", "Yes")                        # Specify levels
)

# Plot the ROC curve
plot(roc_tree, main = "ROC Curve for Decision Tree")

roc_tree$auc #auc: 0.7647

# TRAIN A BAGGED DECISION TREE PREDICTING ATTRITION
# DO 10-FOLD CV
# USE ROC/AUC AS THE VALIDATION METRIC
bagged_model = 
  train(
    Attrition ~ ., # formula
    data = training_set[keep_index, ] %>% 
      drop_na(),
    method = "treebag",                   # Bagged decision tree method
    trControl = trainControl(
      method = "cv", number = 10,         # 10-fold cross validation
      classProbs = TRUE,                  # Enable probability predictions
      summaryFunction = twoClassSummary   # Use twoClassSummary to compute AUC
    ),
    metric = "ROC" # "ROC" gives us AUC & silences warning about Accuracy
  )

bagged_model #display model output 

bagged_model$finalModel # number of trees: 25

bagged_model$resample # cross validation results

important_vars_bagged = varImp(bagged_model)

important_vars_bagged  

## used the bagged model to make predictions using the test set
# GET ROC CURVES AND AUC FOR BOTH MODELS ON THE VALIDATION SET, WHICH PERFORMS BETTER?
# COMPARE VALIDATION PERFORMANCE TO THE K-FOLD AUC (CALLED ROC), ARE TEHY THE SAME?
# Predict probabilities for the test set
test_probabilities = predict(bagged_model, newdata = test_set, type = "prob")

# Predict class labels
test_predictions = predict(bagged_model, newdata = test_set, type = "raw")

# Calculate ROC curve
roc_test = roc(
  response = test_set$Attrition,
  predictor = test_probabilities[ , "Yes"],  # Probabilities for "Yes"
  levels = c("No", "Yes")                    # Specify levels
)

# Plot the ROC curve
plot(roc_test, main = "ROC Curve for Bagged Model on Test Set")

# Calculate AUC
auc_test = auc(roc_test)
print(paste("Test Set AUC:", round(auc_test, 4))) #AUC: 0.9624

### random forest model ###
## model training and validation
rf_model = 
  train(
    Attrition ~ ., # formula
    data = training_set[keep_index, ] %>% 
      drop_na(),
    method = "rf",                         # Random Forest method
    trControl = trainControl(
      method = "cv", number = 10,         # 10-fold cross-validation
      classProbs = TRUE,                  # Enable probability predictions
      summaryFunction = twoClassSummary   # Use twoClassSummary to compute AUC
    ),
    metric = "ROC"       # "ROC" gives us AUC & silences warning about Accuracy
  )

rf_model # summary

rf_model$finalModel # details of the Random Forest model

rf_model$resample # cross-validation results

important_vars_rf = varImp(rf_model)

important_vars_rf  


# Predict probabilities on the test set
forest_test_prob = predict(bagged_model, newdata = test_set, type = "prob")

# Predict class labels
forest_test_pred = predict(bagged_model, newdata = test_set, type = "raw")


# calculate and plot ROC and ROC Curve
roc_rf = roc(
  response = test_set$Attrition,                     # True labels
  predictor = predict(rf_model, test_set, type = "prob")[ , "Yes"], # Probabilities for "Yes"
  levels = c("No", "Yes")                            # Specify levels
)

# Plot the ROC curve
plot(roc_rf, main = "ROC Curve for Random Forest Model", col = "blue", lwd = 2)

# print auc
roc_rf$auc  #auc: 0.9708

