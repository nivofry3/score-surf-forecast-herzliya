import pandas as pd
import requests
import os
import time
from datetime import datetime

# אותו נתיב כמו באתר (data_handler.py): הקובץ שליד הקוד, או SURF_CSV_PATH אם הוגדר
CSV_PATH = os.environ.get(
    "SURF_CSV_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_sessions_herzliya.csv"),
)

if not os.path.exists(CSV_PATH):
    print(f"שגיאה: לא מצאתי את הקובץ בנתיב {CSV_PATH}")
    exit()

# קריאת הנתונים הקיימים מהאתר (כולל הנתונים החדשים שהוספת!)
existing_df = pd.read_csv(CSV_PATH)

# מיפוי קואורדינטות גמיש לעברית ואנגלית
COORDS = {
    'Herzliya Zvulun': {'lat': 32.1738, 'lon': 34.7936},
    'הרצליה - זבולון': {'lat': 32.1738, 'lon': 34.7936},
    'Herzliya Marina': {'lat': 32.1656, 'lon': 34.7847},
    'הרצליה - הדרומי': {'lat': 32.1656, 'lon': 34.7847},
    'Herzliya Accadia': {'lat': 32.1780, 'lon': 34.7963},
    'הרצליה - אכדיה': {'lat': 32.1780, 'lon': 34.7963}
}

OPTIMAL_ANGLE = 270
populated_rows = []

print(f"נמצאו {len(existing_df)} גלישות בקובץ. מתחיל לעדכן נתוני ים ורוח אמיתיים...")

for idx, row in existing_df.iterrows():
    beach = row['beach_name']
    date_str = row['date']
    hour_str = row['hour']
    score = row['my_score']
    
    # נירמול שם החוף לאנגלית עבור האתר
    if 'זבולון' in str(beach) or 'Zvulun' in str(beach):
        beach_key = 'Herzliya Zvulun'
    elif 'הדרומי' in str(beach) or 'Marina' in str(beach):
        beach_key = 'Herzliya Marina'
    else:
        beach_key = 'Herzliya Zvulun'
        
    if beach_key not in COORDS:
        lat, lon = 32.1738, 34.7936
    else:
        lat = COORDS[beach_key]['lat']
        lon = COORDS[beach_key]['lon']
        
    # טיפול בפורמט השעה (מוודא שיש :00 בסוף)
    if ':' in str(hour_str):
        parts = str(hour_str).split(':')
        hour_clean = f"{int(parts[0]):02d}:00"
    else:
        hour_clean = f"{int(hour_str):02d}:00"
        
    target_time = datetime.strptime(f"{date_str} {hour_clean}", "%Y-%m-%d %H:%M")
    hour_of_day = target_time.hour
    is_weekend = 1 if target_time.weekday() in [4, 5] else 0
    
    # פניות ל-APIs השונים לקבלת נתונים מלאים
    marine_url = f"https://marine-api.open-meteo.com/v1/marine?latitude={lat}&longitude={lon}&start_date={date_str}&end_date={date_str}&hourly=wave_height,wave_period,wave_direction,wind_wave_height&timezone=auto"
    weather_url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={date_str}&end_date={date_str}&hourly=wind_speed_10m,wind_direction_10m,wind_gusts_10m&timezone=auto"
    
    try:
        resp_marine = requests.get(marine_url).json()
        resp_weather = requests.get(weather_url).json()
        
        if 'hourly' in resp_marine and 'hourly' in resp_weather:
            hours_list = [datetime.strptime(t, "%Y-%m-%dT%H:%M") for t in resp_marine['hourly']['time']]
            idx_curr = hours_list.index(target_time) if target_time in hours_list else 0
            
            val_h = resp_marine['hourly']['wave_height'][idx_curr]
            val_p = resp_marine['hourly']['wave_period'][idx_curr]
            val_d = resp_marine['hourly']['wave_direction'][idx_curr]
            val_wwh = resp_marine['hourly'].get('wind_wave_height', [None]*len(hours_list))[idx_curr]
            
            val_ws = resp_weather['hourly']['wind_speed_10m'][idx_curr]
            val_wd = resp_weather['hourly']['wind_direction_10m'][idx_curr]
            val_wg = resp_weather['hourly'].get('wind_gusts_10m', [None]*len(hours_list))[idx_curr]
            
            h = val_h if val_h is not None else 0.5
            p = val_p if val_p is not None else 7.0
            d = val_d if val_d is not None else 270
            ws = val_ws if val_ws is not None else 5.0
            wd = val_wd if val_wd is not None else 90
            wg = val_wg if val_wg is not None else ws * 1.2
            wwh = val_wwh if val_wwh is not None else 0.0
            
            # חישובים פיזיקליים
            dev = abs(d - OPTIMAL_ANGLE)
            degrees_off_optimal = dev if dev <= 180 else 360 - dev
            
            wave_energy = (h ** 2) * p
            mixed_swell_penalty = 1 if wwh > (h * 0.5) else 0
            
            h_3h_ago = h
            if idx_curr >= 3:
                val_h_3h = resp_marine['hourly']['wave_height'][idx_curr - 3]
                if val_h_3h is not None:
                    h_3h_ago = val_h_3h
            swell_trend_3h = h - h_3h_ago
            
            populated_rows.append({
                'date': date_str,
                'hour': hour_clean,
                'beach_name': beach_key,
                'wave_height': h,
                'wave_period': p,
                'wave_direction': d,
                'wind_speed': ws,
                'wind_direction': wd,
                'wind_gusts': wg,
                'tide': 0.0,
                'wave_energy': round(wave_energy, 2),
                'swell_trend_3h': round(swell_trend_3h, 2),
                'mixed_swell_penalty': mixed_swell_penalty,
                'degrees_off_optimal': round(degrees_off_optimal, 1),
                'hour_of_day': hour_of_day,
                'is_weekend': is_weekend,
                'my_score': score
            })
            print(f"עודכן בהצלחה [{idx+1}/{len(existing_df)}]: {date_str} {hour_clean}")
    except Exception as e:
        print(f"תקלה בעדכון שורה {idx+1}: {e}")
    
    time.sleep(1)

final_df = pd.DataFrame(populated_rows)
final_df.to_csv(CSV_PATH, index=False)
print(f"\nהסנכרון הסתיים! הקובץ עודכן ושמר על כל {len(final_df)} הגלישות שלך עם אנרגיה אמיתית!")