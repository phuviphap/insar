import smtplib
import json
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

def load_email_config():
    # Try to find email.json in config folder
    # Assuming this script is in modules/python/utils/
    # Project root is ../../../
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    config_path = os.path.join(project_root, 'config', 'email.json')
    
    if not os.path.exists(config_path):
        # Fallback to root directory
        config_path_root = os.path.join(project_root, 'email.json')
        if os.path.exists(config_path_root):
             config_path = config_path_root
        else:
            return None
        
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading email config: {e}")
        return None

def send_notification(subject, body):
    config = load_email_config()
    if not config:
        print("Email configuration not found (config/email.json). Skipping notification.")
        return

    sender_email = config.get("sender_email")
    sender_password = config.get("sender_password")
    receiver_email = config.get("receiver_email")
    smtp_server = config.get("smtp_server", "smtp.gmail.com")
    smtp_port = config.get("smtp_port", 587)

    if not all([sender_email, sender_password, receiver_email]):
        print("Incomplete email configuration. Skipping notification.")
        return

    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = receiver_email
    msg['Subject'] = subject

    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(sender_email, sender_password)
        text = msg.as_string()
        server.sendmail(sender_email, receiver_email, text)
        server.quit()
        print(f"Notification email sent to {receiver_email}")
    except Exception as e:
        print(f"Failed to send email notification: {e}")
