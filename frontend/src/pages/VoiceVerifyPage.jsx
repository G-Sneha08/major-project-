import React from 'react';
import VoiceBiometricPage from './VoiceBiometricPage';

export default function VoiceVerifyPage({ preselectedUser, currentUser, onRequireLogin }) {
  return (
    <VoiceBiometricPage
      mode="verification"
      selectedUser={preselectedUser}
      currentUser={currentUser}
      onRequireLogin={onRequireLogin}
    />
  );
}
