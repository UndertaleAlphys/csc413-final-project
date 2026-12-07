
## Introduction
The deep learning model we built for this project is capable of analysing English business review text to produce a sentiment score which may be mapped to a 1-5 star score. The model’s             architecture involves an encoder-only Transformer stack which utilizes modern BPE+CLS Tokenization techniques. 

## Model
<img width="972" height="600" alt="37307550-c4cc-443c-8dc9-a6af5fb80a80" src="https://github.com/user-attachments/assets/332d02a9-dbcd-4bcf-ba8b-55c298db299a" />

There are a total of 8,743,428 parameters: <br>
    • Token Embedding: 8000 × 384 = 3,072,000 <br>
    • Learnable Positional Embedding: 256 × 384 = 98,304 <br>
    • Transformer Encoder: 4 × 1,380,736 = 5,522,944 <br>
    • Self-Attention: 591,360 <br>
    • Encoder FFN: 787,840 <br>
    • Layer Norm: 768 <br>
    • FFN: 49,408 <br>
    • Learnable Threshold: 4
   
This was the best correct prediction our model made: <br>
    • Test Index: 28397 <br>
    • Ground Truth: Class 1 / Prediction: Class 1 <br>
    • Probabilities: Class 1: 99.91% | Class 2: 0.08% | Class 3: 0.01% | Class 4: 0.00% | Class 5: 0.00% <br>
    • Review Text: If I could give no stars I would.  Horrible staff.  They are rude.  Dr. put my daughter on Disability, then refused to sign the paperwork when he couldn't figure out what's      wrong with her.  So not only is she still in a lot of pain she's broke.  Do not go to this Doctor.

You can see the model is almost 100% confident that the review is a 1 star out of 5. It most likely picked up on words/sentences like "Horrible", "rude", "Do not go".

This was the worst wrong prediction our model made: <br>
     • Test Index: 143750 <br>
     • Ground Truth: Class 5 / Prediction: Class 1 <br>
     • Probabilities: Class 1: 99.75% | Class 2: 0.23% | Class 3: 0.02% | Class 4: 0.00% | Class 5: 0.00% <br>
     • Review Text: I gave this place 5 stars ...... 5 negative stars that is.   Took the family, looks nothing like the pics online..... 3 tables, poor service, some food under cooked some over cooked. Used a groupon  (got scammed), had to pay additional. What a mess of a place............ We will never go again, do yourself a favor go to McDonalds instead.

This seems to be an error on the user's part, the review is quite negative of the restaurant, but the user gave it a score of 5 out of 5 stars. The model picked up on the negative sentiment, but since the user didn't correctly reflect their sentiment in the score, the model got the prediction very wrong. 

## Data:
Our project uses the review file from the Yelp Open Dataset that is provided by Yelp. It contained 6,990,280 reviews from 1,987,929 users across various business categories. Each review record includeded the review text, star rating, user and business IDs, date, and "useful", "funny", and "cool" vote counts. For this project, we used the review text as the model input and the star rating
provided by its author as the target label, with five classes corresponding to 1 ~ 5 stars. No manual labeling was required as these ratings are included in the dataset.

The number and proportion of reviews for each rating are shown in the figure below. The distribution indicates that the classes are imbalanced: five-star reviews account for 46.23% of the data, while two-star reviews account for 7.79%. 

<img width="690" height="390" alt="9ce66bcb-1433-42e9-af6c-3e43bcbac082" src="https://github.com/user-attachments/assets/cb438ac1-b6d6-4612-9515-380c6b057326" />

Furthermore, the following figure shows the review lengths measured in words that are separated by whitespace. The average length is 104.78 words, the median is 75 words, and 95% of reviews contain no more than 290 words. These statistics indicate that the review lengths vary considerably, and longer sequences may require more computation and memory.

<img width="683" height="383" alt="ff12636d-2673-411d-8dca-d594afd34339" src="https://github.com/user-attachments/assets/768eb7b2-f391-4392-b5a8-67949f479dc6" />

There were no data augmentation techniques applied to this project, as the training data was text and changing words in a sentence can easily alter its meaning or break grammar. 

To partition the data, we grouped all reviews by user. If two users shared at least one identical normalized review text, we merged all their reviews into the same group, and repeated this process
until no separate groups shared identical text. Next, we randomly split the groups into training, validation, and test sets using a fixed random seed of 1 to make the split reproducible. We assigned approximately 90% of groups to training, 5% to validation, and 5% to testing. The resulting splits contained 6,293,902, 348,138, and 348,240 reviews respectively. This grouping ensures that neither users nor identical texts appear across different splits, allowing us to evaluate model performance on reviews from unseen users.
  
## Training:
<img width="1186" height="390" alt="image" src="https://github.com/user-attachments/assets/0759a68b-658f-42d0-a56e-01e3831acc39" />

Hyperparameters: <br>
    • Since roughly 62% of data are within 128 tokens, and roughly 87% of data are within 256 tokens, we chose MAX_LEN=256. <br>
    • LLMs usually use dim=768 for token embedding dimensionality, but since we had a smaller classifier, we reduced D_MODEL by half to 384. <br>
    • We set 4 Transformer heads and didn't tune this hyperparameter much. <br>
    • We chose 4 Transformer layers to save time. <br>
    • We left FFN single-layered as it improved performance. <br>
    
## Results:
In the training stages for our model, our main measures for evaluation were the training/validation accuracy and the training/validation loss. We used Negative Log-Likelihood loss instead of Cross Entropy Loss because this was an ordinal regression problem and NLL loss allows the model to optimize the negative log-likelihood of the predicted class probabilities across the ordered categories. Furthermore the model outputs log-probabilities directly without applying softmax, and cross entropy loss expects raw logits.  

Alongside training/validation accuracy, we used Mean Absolute Error and also used confusion matrices to see which stars the model predicted for the best, and which stars the model predicted for the worst, and see where the model was most confused. 

The model with the ideal hyperparameters obtained a validation loss of 0.8776363977372197, a validation MAE of 0.3430478718209446 and a validation accuracy of 0.6974303293521534. Below is the validation confusion matrix:

<img width="671" height="590" alt="image (1)" src="https://github.com/user-attachments/assets/cab9a5bf-0d22-4745-9ec4-82747f925717" />

Once we had finalized our model, the model then made predictions on our test set which would show us how well it generalized. The model obtained a test loss of 0.8750945129313081, test MAE of 0.3443429818515966 and a test accuracy of 0.6956122214564668. Below is the test confusion matrix:

<img width="1549" height="1217" alt="download" src="https://github.com/user-attachments/assets/a59bf689-13d3-4728-83a3-e1b7c4e82ad6" />

This provides some insight on where things went right and wrong. Expectedly, the model predicted best for 1 star reviews and 5 star reviews. This is most likely because these two are the extreme sides of the sentiment a user can have, and there must have been a lot of common language between equally rated reviews the model easily could have picked up on. 

The model seemed to struggle more with 2, 3 and 4 star reviews, but if you notice, the model doesn't tend to get the prediction extremely wrong, it's usually off by 1 star. Take class 2 stars for examples, you can see that most of the misclassifications are either 1 star or 3 stars, and that same behaviour is consistent across all the star classes. What this tells us is that the model is capable on picking up on the general sentiment a user has but is maybe struggling with picking up on the nuance a user may have.

It's also worth pointing out that maybe the users themselves may have a tough time classifying whether they should give a 2, 3 or 4 star review. If you have a very bad experience with a restaurant for example that's easily a 1 out 5, if you had a very good experience then it's easily a 5 out of 5, but giving more middling scores could require a bit more thought and analysis. So when a user gives a score of 2, 3 or 4 stars, they could be leaving out context in their review, which could lead the model to make a misclassification.

Regardless we still believe the model performed reasonably well, while the final testing accuracy does leave more to be desired, it doesn't tend to get predictions extremely wrong and usually picks up on general sentiment from a user and is more on average able to make the correct prediction. 

## Ethical Consideration:
Sentiment analysis models have a number of potential societal impacts and harmful consequences. Models such as the one we have built has the potential to misinterpret a user’s writing. Additionally, such models may be used to filter legitimate user content such as reviews in order to create a forced narrative, be it positive or negative. Sentiment analysis models also pose the risk of being used to analyse user data without consent. 

By nature of the model we have constructed, we are only classifying whether a review rates a business positively or negatively. As such, our model will be unable to classify or correctly interpret more nuanced texts or reviews. This inability for nuance further feeds into the potential for misinterpretation, requiring delicate use to prevent negative outcomes. Additionally, as the training set consists primarily of user-generated content, there may be certain human-based biases which may correlate to unfair connotations as to what may classify as a positive or negative feature in any given review.

Furthermore, we acknowledge that our dataset itself is biased. Specifically, all reviews are for businesses in North America from a select few cities. This bias in our dataset will cause our model trained on this dataset to only understand connotations relevant to such reviews, allowing for the possibility for unrelating texts (such as those using British English or businesses from elsewhere in the world) to be incorrectly classified.

## Authors
This was our work split: <br>
    • Daniel Allen was responsible for implementing the transformer encoder stack using PyTorch libraries and ensuring the model is well-connected. <br>
    • Jiayi ZHang was responsible for implementing the BPE tokenization algorithm, along with the related CLS token and pooling. <br>
    • Abbas Peermohammed was responsible for properly integrating input embeddings and positional encoding, along with the final MLP layer. <br>
    • Xiaole Fan was responsible for all dataset formatting and cleaning, including the training pipeline. <br>
