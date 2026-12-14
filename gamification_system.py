"""
Gamification & Engagement System
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import os
import json
from config import *

class GamificationSystem:
    def __init__(self):
        """
        Initialize gamification system
        """
        self.logs_dir = LOGS_DIR
        self.output_dir = OUTPUT_DIR
        
        # Gamification settings
        self.gamification_settings = {
            'points_per_compliant_detection': 10,
            'points_per_perfect_score': 5,
            'bonus_points_streak': 50,
            'penalty_points_violation': -5,
            'daily_bonus_threshold': 100,
            'weekly_bonus_threshold': 500,
            'monthly_bonus_threshold': 2000
        }
        
        # Badge definitions
        self.badge_definitions = {
            'safety_champion': {
                'name': 'Safety Champion',
                'description': 'Perfect compliance for 7 consecutive days',
                'icon': '🏆',
                'points_required': 700,
                'streak_required': 7
            },
            'ppe_master': {
                'name': 'PPE Master',
                'description': '100% compliance rate for 30 days',
                'icon': '🛡️',
                'points_required': 3000,
                'compliance_rate_required': 1.0,
                'days_required': 30
            },
            'zone_guardian': {
                'name': 'Zone Guardian',
                'description': 'Perfect compliance in high-risk zones',
                'icon': '🚧',
                'points_required': 1000,
                'high_risk_perfect_days': 5
            },
            'mentor': {
                'name': 'Safety Mentor',
                'description': 'Help others achieve compliance',
                'icon': '👨‍🏫',
                'points_required': 1500,
                'mentoring_sessions': 10
            },
            'early_bird': {
                'name': 'Early Bird',
                'description': 'Perfect compliance in early morning shifts',
                'icon': '🌅',
                'points_required': 500,
                'early_shift_perfect_days': 10
            },
            'night_owl': {
                'name': 'Night Owl',
                'description': 'Perfect compliance in night shifts',
                'icon': '🦉',
                'points_required': 500,
                'night_shift_perfect_days': 10
            }
        }
        
        # Leaderboard settings
        self.leaderboard_settings = {
            'daily_rankings': True,
            'weekly_rankings': True,
            'monthly_rankings': True,
            'all_time_rankings': True,
            'top_players_count': 10
        }
        
        # Load existing data
        self.worker_data = self.load_worker_data()
        self.leaderboard_data = self.load_leaderboard_data()
    
    def load_worker_data(self):
        """Load worker gamification data"""
        csv_path = self.logs_dir / "worker_gamification.csv"
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                df['last_updated'] = pd.to_datetime(df['last_updated'])
                return df
            except Exception as e:
                print(f"Error loading worker data: {e}")
        return pd.DataFrame()
    
    def load_leaderboard_data(self):
        """Load leaderboard data"""
        csv_path = self.logs_dir / "leaderboard.csv"
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                df['date'] = pd.to_datetime(df['date'])
                return df
            except Exception as e:
                print(f"Error loading leaderboard data: {e}")
        return pd.DataFrame()
    
    def calculate_points(self, compliance_result, worker_id, role="general_worker"):
        """
        Calculate points for a worker based on compliance
        """
        points = 0
        bonus_points = 0
        
        # Base points for compliance
        if compliance_result['compliant']:
            points += self.gamification_settings['points_per_compliant_detection']
            
            # Perfect score bonus
            if compliance_result['score'] >= 100:
                points += self.gamification_settings['points_per_perfect_score']
        
        # Violation penalties
        if compliance_result['violations']:
            points += len(compliance_result['violations']) * self.gamification_settings['penalty_points_violation']
        
        # Streak bonus
        streak = self.get_worker_streak(worker_id)
        if streak >= 5:
            bonus_points += self.gamification_settings['bonus_points_streak']
        
        # Role-specific bonuses
        if role in ['welder', 'electrician']:  # High-risk roles
            if compliance_result['compliant']:
                bonus_points += 5
        
        return points + bonus_points
    
    def update_worker_stats(self, worker_id, points, compliance_result, role="general_worker"):
        """
        Update worker statistics and achievements
        """
        current_time = datetime.now()
        
        # Get or create worker record
        if not self.worker_data.empty and 'worker_id' in self.worker_data.columns and worker_id in self.worker_data['worker_id'].values:
            worker_idx = self.worker_data[self.worker_data['worker_id'] == worker_id].index[0]
            worker_record = self.worker_data.iloc[worker_idx].copy()
        else:
            # Create new worker record
            worker_record = {
                'worker_id': worker_id,
                'total_points': 0,
                'daily_points': 0,
                'weekly_points': 0,
                'monthly_points': 0,
                'current_streak': 0,
                'longest_streak': 0,
                'total_detections': 0,
                'compliant_detections': 0,
                'perfect_scores': 0,
                'badges_earned': '',
                'last_updated': current_time,
                'role': role
            }
        
        # Update statistics
        worker_record['total_points'] += points
        worker_record['daily_points'] += points
        worker_record['weekly_points'] += points
        worker_record['monthly_points'] += points
        worker_record['total_detections'] += 1
        
        if compliance_result['compliant']:
            worker_record['compliant_detections'] += 1
            worker_record['current_streak'] += 1
            worker_record['longest_streak'] = max(worker_record['longest_streak'], worker_record['current_streak'])
        else:
            worker_record['current_streak'] = 0
        
        if compliance_result['score'] >= 100:
            worker_record['perfect_scores'] += 1
        
        worker_record['last_updated'] = current_time
        
        # Check for new badges
        new_badges = self.check_badge_eligibility(worker_record)
        if new_badges:
            existing_badges = worker_record['badges_earned'].split(',') if worker_record['badges_earned'] else []
            all_badges = list(set(existing_badges + new_badges))
            worker_record['badges_earned'] = ','.join([b for b in all_badges if b])
        
        # Update or add worker record
        if not self.worker_data.empty and 'worker_id' in self.worker_data.columns and worker_id in self.worker_data['worker_id'].values:
            self.worker_data.iloc[worker_idx] = worker_record
        else:
            new_df = pd.DataFrame([worker_record])
            self.worker_data = pd.concat([self.worker_data, new_df], ignore_index=True)
        
        return worker_record, new_badges
    
    def check_badge_eligibility(self, worker_record):
        """
        Check if worker is eligible for new badges
        """
        new_badges = []
        
        # Safety Champion badge
        if (worker_record['current_streak'] >= self.badge_definitions['safety_champion']['streak_required'] and
            'safety_champion' not in worker_record['badges_earned']):
            new_badges.append('safety_champion')
        
        # PPE Master badge
        compliance_rate = worker_record['compliant_detections'] / worker_record['total_detections'] if worker_record['total_detections'] > 0 else 0
        if (compliance_rate >= self.badge_definitions['ppe_master']['compliance_rate_required'] and
            worker_record['total_detections'] >= 30 and
            'ppe_master' not in worker_record['badges_earned']):
            new_badges.append('ppe_master')
        
        # Early Bird badge (simplified check)
        if (worker_record['total_points'] >= self.badge_definitions['early_bird']['points_required'] and
            'early_bird' not in worker_record['badges_earned']):
            new_badges.append('early_bird')
        
        # Night Owl badge (simplified check)
        if (worker_record['total_points'] >= self.badge_definitions['night_owl']['points_required'] and
            'night_owl' not in worker_record['badges_earned']):
            new_badges.append('night_owl')
        
        return new_badges
    
    def get_worker_streak(self, worker_id):
        """
        Get current compliance streak for worker
        """
        if not self.worker_data.empty and 'worker_id' in self.worker_data.columns and worker_id in self.worker_data['worker_id'].values:
            worker_record = self.worker_data[self.worker_data['worker_id'] == worker_id].iloc[0]
            return worker_record['current_streak']
        return 0
    
    def generate_leaderboard(self, period='daily'):
        """
        Generate leaderboard for specified period
        """
        if self.worker_data.empty:
            return pd.DataFrame()
        
        # Reset period points if needed
        current_time = datetime.now()
        
        if period == 'daily':
            # Reset daily points if new day
            for idx, worker in self.worker_data.iterrows():
                if worker['last_updated'].date() < current_time.date():
                    self.worker_data.at[idx, 'daily_points'] = 0
        
        elif period == 'weekly':
            # Reset weekly points if new week
            current_week = current_time.isocalendar()[1]
            for idx, worker in self.worker_data.iterrows():
                worker_week = worker['last_updated'].isocalendar()[1]
                if worker_week < current_week:
                    self.worker_data.at[idx, 'weekly_points'] = 0
        
        elif period == 'monthly':
            # Reset monthly points if new month
            current_month = current_time.month
            for idx, worker in self.worker_data.iterrows():
                if worker['last_updated'].month < current_month:
                    self.worker_data.at[idx, 'monthly_points'] = 0
        
        # Generate leaderboard
        if period == 'daily':
            leaderboard = self.worker_data.nlargest(self.leaderboard_settings['top_players_count'], 'daily_points')
        elif period == 'weekly':
            leaderboard = self.worker_data.nlargest(self.leaderboard_settings['top_players_count'], 'weekly_points')
        elif period == 'monthly':
            leaderboard = self.worker_data.nlargest(self.leaderboard_settings['top_players_count'], 'monthly_points')
        else:  # all_time
            leaderboard = self.worker_data.nlargest(self.leaderboard_settings['top_players_count'], 'total_points')
        
        return leaderboard[['worker_id', f'{period}_points' if period != 'all_time' else 'total_points', 
                           'current_streak', 'badges_earned', 'role']].copy()
    
    def get_worker_rank(self, worker_id, period='daily'):
        """
        Get worker's rank in leaderboard
        """
        leaderboard = self.generate_leaderboard(period)
        
        if worker_id in leaderboard['worker_id'].values:
            rank = leaderboard[leaderboard['worker_id'] == worker_id].index[0] + 1
            return rank
        return None
    
    def create_gamification_dashboard(self):
        """
        Create gamification dashboard data
        """
        dashboard_data = {
            'timestamp': datetime.now().isoformat(),
            'total_workers': len(self.worker_data),
            'leaderboards': {
                'daily': self.generate_leaderboard('daily').to_dict('records'),
                'weekly': self.generate_leaderboard('weekly').to_dict('records'),
                'monthly': self.generate_leaderboard('monthly').to_dict('records'),
                'all_time': self.generate_leaderboard('all_time').to_dict('records')
            },
            'badge_statistics': self.get_badge_statistics(),
            'top_performers': self.get_top_performers(),
            'recent_achievements': self.get_recent_achievements()
        }
        
        return dashboard_data
    
    def get_badge_statistics(self):
        """
        Get badge statistics across all workers
        """
        badge_stats = {}
        
        for badge_id, badge_info in self.badge_definitions.items():
            count = 0
            for _, worker in self.worker_data.iterrows():
                if badge_id in str(worker['badges_earned']):
                    count += 1
            badge_stats[badge_id] = {
                'name': badge_info['name'],
                'icon': badge_info['icon'],
                'description': badge_info['description'],
                'earned_count': count,
                'percentage': (count / len(self.worker_data) * 100) if len(self.worker_data) > 0 else 0
            }
        
        return badge_stats
    
    def get_top_performers(self):
        """
        Get top performers in various categories
        """
        if self.worker_data.empty:
            return {}
        
        return {
            'highest_points': self.worker_data.loc[self.worker_data['total_points'].idxmax()].to_dict(),
            'longest_streak': self.worker_data.loc[self.worker_data['longest_streak'].idxmax()].to_dict(),
            'most_perfect_scores': self.worker_data.loc[self.worker_data['perfect_scores'].idxmax()].to_dict(),
            'most_badges': self.worker_data.loc[self.worker_data['badges_earned'].str.len().idxmax()].to_dict()
        }
    
    def get_recent_achievements(self):
        """
        Get recent achievements (simplified)
        """
        # This would typically track recent badge awards
        return [
            {
                'worker_id': 'W001',
                'badge': 'Safety Champion',
                'icon': '🏆',
                'timestamp': datetime.now().isoformat()
            }
        ]
    
    def save_gamification_data(self):
        """
        Save gamification data to files
        """
        # Save worker data
        worker_csv_path = self.logs_dir / "worker_gamification.csv"
        self.worker_data.to_csv(worker_csv_path, index=False)
        
        # Save leaderboard data
        leaderboard_data = []
        for period in ['daily', 'weekly', 'monthly', 'all_time']:
            leaderboard = self.generate_leaderboard(period)
            for idx, row in leaderboard.iterrows():
                leaderboard_data.append({
                    'date': datetime.now().isoformat(),
                    'period': period,
                    'rank': idx + 1,
                    'worker_id': row['worker_id'],
                    'points': row[f'{period}_points' if period != 'all_time' else 'total_points'],
                    'streak': row['current_streak'],
                    'badges': row['badges_earned'],
                    'role': row['role']
                })
        
        leaderboard_df = pd.DataFrame(leaderboard_data)
        leaderboard_csv_path = self.logs_dir / "leaderboard.csv"
        leaderboard_df.to_csv(leaderboard_csv_path, index=False)
        
        # Save dashboard data
        dashboard_data = self.create_gamification_dashboard()
        dashboard_path = self.output_dir / f"gamification_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(dashboard_path, 'w') as f:
            json.dump(dashboard_data, f, indent=2, default=str)
        
        return dashboard_path

def test_gamification_system():
    """Test the gamification system"""
    system = GamificationSystem()
    
    print("🧪 Testing gamification system...")
    
    # Simulate worker activities
    test_workers = [
        {'id': 'W001', 'role': 'welder'},
        {'id': 'W002', 'role': 'electrician'},
        {'id': 'W003', 'role': 'general_worker'}
    ]
    
    # Simulate compliance results
    test_scenarios = [
        {'compliant': True, 'score': 100, 'violations': []},
        {'compliant': True, 'score': 95, 'violations': []},
        {'compliant': False, 'score': 60, 'violations': ['NO-Hardhat']},
        {'compliant': True, 'score': 100, 'violations': []},
        {'compliant': True, 'score': 100, 'violations': []}
    ]
    
    for worker in test_workers:
        print(f"\n👷 Processing worker: {worker['id']} ({worker['role']})")
        
        for i, scenario in enumerate(test_scenarios):
            points = system.calculate_points(scenario, worker['id'], worker['role'])
            worker_record, new_badges = system.update_worker_stats(
                worker['id'], points, scenario, worker['role']
            )
            
            print(f"   Detection {i+1}: {points} points, Score: {scenario['score']}%")
            if new_badges:
                print(f"   🏆 New badges earned: {', '.join(new_badges)}")
    
    # Generate leaderboards
    print(f"\n📊 Leaderboards:")
    for period in ['daily', 'weekly', 'monthly', 'all_time']:
        leaderboard = system.generate_leaderboard(period)
        if not leaderboard.empty:
            print(f"\n{period.upper()} LEADERBOARD:")
            for idx, row in leaderboard.head(3).iterrows():
                points_col = f'{period}_points' if period != 'all_time' else 'total_points'
                print(f"   {idx+1}. {row['worker_id']}: {row[points_col]} points (Streak: {row['current_streak']})")
    
    # Get badge statistics
    badge_stats = system.get_badge_statistics()
    print(f"\n🏆 Badge Statistics:")
    for badge_id, stats in badge_stats.items():
        print(f"   {stats['icon']} {stats['name']}: {stats['earned_count']} workers ({stats['percentage']:.1f}%)")
    
    # Save data
    dashboard_path = system.save_gamification_data()
    print(f"\n💾 Gamification dashboard saved to {dashboard_path}")
    
    print("✅ Gamification system test completed")

if __name__ == "__main__":
    test_gamification_system()
