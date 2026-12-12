import React, { useState } from 'react';
import Navbar from './components/Navbar';
import RegisterPage from './pages/RegisterPage';
import FaceEnrollPage from './pages/FaceEnrollPage';
import FaceVerifyPage from './pages/FaceVerifyPage';
import VoiceEnrollPage from './pages/VoiceEnrollPage';
import VoiceVerifyPage from './pages/VoiceVerifyPage';
import DashboardPage from './pages/DashboardPage';
import LoginPage from './pages/LoginPage';
import { apiFetch } from './utils/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('register');
  const [selectedUser, setSelectedUser] = useState('');
  const [currentUser, setCurrentUser] = useState(null);
  const [authChecked, setAuthChecked] = useState(false);

  React.useEffect(() => {
    apiFetch('/api/v1/auth/me')
      .then(async (response) => {
        if (response.ok) {
          const userData = await response.json();
          setCurrentUser(userData);
          setSelectedUser(userData.user_id || '');
        }
      })
      .finally(() => setAuthChecked(true));
  }, []);

  const handleLogout = async () => {
    try {
      await apiFetch('/api/v1/auth/logout', { method: 'POST' }, currentUser);
    } finally {
      setCurrentUser(null);
      setSelectedUser('');
      setActiveTab('login');
    }
  };

  const handleUserSelectForEnroll = (userId) => {
    setSelectedUser(userId);
    setActiveTab('enroll');
  };

  const handleEnrollSuccess = (userId) => {
    setSelectedUser(userId);
    setActiveTab('verify');
  };

  const handleVoiceEnrollSuccess = (userId) => {
    setSelectedUser(userId);
    setActiveTab('voice-verify');
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        currentUser={currentUser}
        onLogin={() => setActiveTab('login')}
        onLogout={handleLogout}
      />

      <main style={{ flex: 1, padding: '2rem 1.5rem', maxWidth: '1350px', width: '100%', margin: '0 auto' }}>
        {!authChecked ? (
          <div>Checking account session...</div>
        ) : activeTab === 'login' ? (
          <LoginPage onLoginSuccess={(user) => {
            setCurrentUser(user);
            setSelectedUser(user.user_id || '');
            setActiveTab('register');
          }} />
        ) : activeTab === 'register' && (
          <RegisterPage
            currentUser={currentUser}
            onRequireLogin={() => setActiveTab('login')}
            onUserSelectForEnroll={handleUserSelectForEnroll}
            onUserSelectForVoiceEnroll={(userId) => {
              setSelectedUser(userId);
              setActiveTab('voice-enroll');
            }}
          />
        )}
        {activeTab === 'enroll' && (
          <FaceEnrollPage
            selectedUser={selectedUser}
            currentUser={currentUser}
            onRequireLogin={() => setActiveTab('login')}
            onEnrollSuccess={handleEnrollSuccess}
          />
        )}
        {activeTab === 'verify' && (
          <FaceVerifyPage
            preselectedUser={selectedUser}
            currentUser={currentUser}
            onRequireLogin={() => setActiveTab('login')}
          />
        )}
        {activeTab === 'voice-enroll' && (
          <VoiceEnrollPage
            selectedUser={selectedUser}
            currentUser={currentUser}
            onRequireLogin={() => setActiveTab('login')}
            onEnrollSuccess={handleVoiceEnrollSuccess}
          />
        )}
        {activeTab === 'voice-verify' && (
          <VoiceVerifyPage
            preselectedUser={selectedUser}
            currentUser={currentUser}
            onRequireLogin={() => setActiveTab('login')}
          />
        )}
        {activeTab === 'dashboard' && (
          <DashboardPage
            currentUser={currentUser}
            onRequireLogin={() => setActiveTab('login')}
          />
        )}
      </main>

      <footer style={{
        borderTop: '1px solid var(--border-color)',
        padding: '1.25rem 2rem',
        backgroundColor: 'rgba(10, 15, 29, 0.95)',
        fontSize: '0.8rem',
        color: 'var(--text-dim)',
        textAlign: 'center'
      }}>
        <div style={{ maxWidth: '1200px', margin: '0 auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
          <div>
            <strong>B.Tech Major Project:</strong> Risk-Adaptive, Privacy-Preserving Face–Voice Biometric Authentication (ATMCG)
          </div>
          <div>
            Stack: InsightFace (ArcFace) &bull; PyTorch &bull; FastAPI &bull; React.js &bull; MySQL &bull; AES-256-GCM
          </div>
        </div>
      </footer>
    </div>
  );
}
