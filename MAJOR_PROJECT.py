import pandas as pd
import nltk
import re
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import emoji
from collections import Counter
from nltk.corpus import stopwords

# Download necessary NLTK resources
nltk.download('vader_lexicon')
nltk.download('punkt')
nltk.download('stopwords')

# Initialize the sentiment analyzer
sid = SentimentIntensityAnalyzer()

# Function to preprocess the chat data
def preprocess_chat(file_path):
    # Try different encodings if utf-8 fails
    encodings = ['utf-8', 'latin-1', 'utf-16']
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as file:
                data = file.readlines()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise UnicodeDecodeError("None of the tried encodings worked for reading the file.")
    
    # Define regex patterns to extract date, time, author, and message
    pattern = r'(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2})\s(AM|PM)\s-\s(.*?):\s(.*)'
    multimedia_pattern = r'(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2})\s(AM|PM)\s-\s(.*?):\s<Media omitted>'
    
    chat_data = []
    for line in data:
        match = re.match(pattern, line)
        multimedia_match = re.match(multimedia_pattern, line)
        if match:
            date, time, period, author, message = match.groups()
            chat_data.append([date, time + ' ' + period, author, message])
        elif multimedia_match:
            date, time, period, author = multimedia_match.groups()
            chat_data.append([date, time + ' ' + period, author, "<Media omitted>"])
        else:
            if chat_data:
                chat_data[-1][-1] += ' ' + line.strip()
    
    df = pd.DataFrame(chat_data, columns=['Date', 'Time', 'Author', 'Message'])
    
    # Convert Date and Time to datetime format
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], errors='coerce')
    df.drop(columns=['Date', 'Time'], inplace=True)
    return df

# Function to analyze sentiments
def analyze_sentiments(df):
    df['Sentiment'] = df['Message'].apply(lambda message: sid.polarity_scores(message)['compound'])
    df['Sentiment_Label'] = df['Sentiment'].apply(lambda score: 'Positive' if score >= 0.05 else ('Negative' if score <= -0.05 else 'Neutral'))
    return df

# Function to generate a word cloud
def generate_wordcloud(messages, title=None):
    text = ' '.join(messages)
    text = emoji.demojize(text)  # Convert emojis to text
    
    if len(text.strip()) == 0:
        print("No valid words found to generate a word cloud.")
        return
    
    stop_words = set(stopwords.words('english'))
    wordcloud = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words).generate(text)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    if title:
        plt.title(title)
    plt.show()

# Function to visualize message frequency
def plot_message_frequency(df):
    df['Date'] = df['Datetime'].dt.date
    date_counts = df['Date'].value_counts().sort_index()
    
    plt.figure(figsize=(15, 5))
    sns.lineplot(x=date_counts.index, y=date_counts.values)
    plt.xticks(rotation=45)
    plt.title('Message Frequency Over Time')
    plt.xlabel('Date')
    plt.ylabel('Number of Messages')
    plt.show()

# Function to analyze communication patterns
def analyze_patterns(df):
    df['Hour'] = df['Datetime'].dt.hour
    hourly_counts = df['Hour'].value_counts().sort_index().reset_index()
    hourly_counts.columns = ['Hour', 'Count']
    
    plt.figure(figsize=(10, 5))
    sns.barplot(x='Hour', y='Count', data=hourly_counts, palette='viridis')
    plt.title('Messages Sent by Hour of the Day')
    plt.xlabel('Hour of the Day')
    plt.ylabel('Number of Messages')
    plt.show()

# Function to analyze messages by day of the week
def analyze_weekday_patterns(df):
    df['DayOfWeek'] = df['Datetime'].dt.day_name()
    weekday_counts = df['DayOfWeek'].value_counts().reindex(
        ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    )
    
    plt.figure(figsize=(10, 5))
    sns.barplot(x=weekday_counts.index, y=weekday_counts.values, palette='muted')
    plt.title('Messages Sent by Day of the Week')
    plt.xlabel('Days of the Week')
    plt.ylabel('Number of Messages')
    plt.show()

# Function to analyze top words by sentiment
def top_words_by_sentiment(df):
    stop_words = set(stopwords.words('english'))
    df['Cleaned_Message'] = df['Message'].apply(lambda x: ' '.join([word for word in x.split() if word.lower() not in stop_words]))
    
    sentiments = ['Positive', 'Negative', 'Neutral']
    for sentiment in sentiments:
        words = ' '.join(df[df['Sentiment_Label'] == sentiment]['Cleaned_Message']).split()
        most_common_words = Counter(words).most_common(10)
        print(f"Top words in {sentiment} messages: {most_common_words}")

# Function to analyze messages by author
def analyze_author_patterns(df):
    author_counts = df['Author'].value_counts().reset_index()
    author_counts.columns = ['Author', 'Count']
    
    plt.figure(figsize=(10, 5))
    sns.barplot(x='Author', y='Count', data=author_counts, palette='coolwarm')
    plt.title('Messages Sent by Each Author')
    plt.xlabel('Author')
    plt.ylabel('Number of Messages')
    plt.xticks(rotation=45)
    plt.show()

# Function to display messages by sentiment
def display_messages_by_sentiment(df, sample_size=5):
    sentiments = ['Positive', 'Negative', 'Neutral']
    for sentiment in sentiments:
        print(f"\n{sentiment} Messages:")
        sentiment_messages = df[df['Sentiment_Label'] == sentiment][['Author', 'Message']].sample(n=sample_size, random_state=1)
        for index, row in sentiment_messages.iterrows():
            print(f"{row['Author']}: {row['Message']}")

# Function to separate messages by sentiment into different DataFrames
def separate_messages_by_sentiment(df):
    positive_messages = df[df['Sentiment_Label'] == 'Positive'].sample(n=5, random_state=1)
    negative_messages = df[df['Sentiment_Label'] == 'Negative'].sample(n=5, random_state=1)
    neutral_messages = df[df['Sentiment_Label'] == 'Neutral'].sample(n=5, random_state=1)
    return positive_messages, negative_messages, neutral_messages

# Function to generate a pie chart of sentiment distribution
def plot_sentiment_pie(df):
    sentiment_counts = df['Sentiment_Label'].value_counts()
    
    plt.figure(figsize=(7, 5))
    plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', colors=['skyblue', 'lightcoral', 'lightgreen'], startangle=140)
    plt.title('Sentiment Distribution')
    plt.show()
    
# Main function
if __name__ == "__main__":
    # File path to the exported WhatsApp chat text file
    file_path = r"C:\Users\kanis\Desktop\NLP\22BCS16783_AAKANKSHA_TEXT.txt"
    try:
        # Preprocess the chat data
        df = preprocess_chat(file_path)
        
        # Debug: Print the first few rows of the dataframe
        print("First few rows of the DataFrame:")
        print(df.head())
        
        # Analyze sentiments
        df = analyze_sentiments(df)
        
        # Generate a word cloud of all messages
        generate_wordcloud(df['Message'], title="Word Cloud of All Messages")
        
        # Generate word clouds by sentiment
        generate_wordcloud(df[df['Sentiment_Label'] == 'Positive']['Message'], title="Word Cloud of Positive Messages")
        generate_wordcloud(df[df['Sentiment_Label'] == 'Negative']['Message'], title="Word Cloud of Negative Messages")
        generate_wordcloud(df[df['Sentiment_Label'] == 'Neutral']['Message'], title="Word Cloud of Neutral Messages")
        
        # Plot message frequency over time
        plot_message_frequency(df)
        
        analyze_patterns(df)
        analyze_weekday_patterns(df)
        
        # Display sentiment distribution
        sentiment_counts = df['Sentiment_Label'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentiment', 'Count']
        plt.figure(figsize=(7, 5))
        sns.barplot(x='Sentiment', y='Count', data=sentiment_counts, palette='pastel')
        plt.title('Sentiment Distribution')
        plt.xlabel('Sentiment')
        plt.ylabel('Number of Messages')
        plt.show()
        
        # Display top words by sentiment
        top_words_by_sentiment(df)
        
        # Analyze messages by author
        analyze_author_patterns(df)
        
        # Display a few messages by sentiment
        display_messages_by_sentiment(df, sample_size=5)
        
        # Separate messages by sentiment
        positive_messages, negative_messages, neutral_messages = separate_messages_by_sentiment(df)
        print("\nSeparate DataFrames created for positive, negative and neutral messages.")

        # Calculate overall sentiment score (average compound score)
        overall_sentiment_score = df['Sentiment'].mean()
        print(f"Overall Sentiment Score: {overall_sentiment_score:.2f}")
        
        # Customize output based on overall sentiment score
        if overall_sentiment_score >= 0.05:
            print("Overall sentiment of this chat is positive.")
        elif overall_sentiment_score <= -0.05:
            print("Overall sentiment of this chat is negative.")
        else:
            print("Overall sentiment of this chat is neutral.")
        
        # Plot pie chart of sentiment distribution
        plot_sentiment_pie(df)
    
    except FileNotFoundError as e:
        print(e)
    except UnicodeDecodeError as e:
        print(e)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

