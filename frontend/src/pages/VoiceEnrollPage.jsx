import React from 'react';
import VoiceBiometricPage from './VoiceBiometricPage';

export default function VoiceEnrollPage({ selectedUser, onEnrollSuccess, currentUser, onRequireLogin }) {
  return (
    <VoiceBiometricPage
      mode="enrollment"
      selectedUser={selectedUser}
      currentUser={currentUser}
      onRequireLogin={onRequireLogin}
      onEnrollSuccess={onEnrollSuccess}
    />
  );
}
