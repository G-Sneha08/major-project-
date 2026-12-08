import React from 'react';
import VoiceBiometricPage from './VoiceBiometricPage';

export default function VoiceVerifyPage({ preselectedUser }) {
  return (
    <VoiceBiometricPage
      mode="verification"
      selectedUser={preselectedUser}
    />
  );
}
