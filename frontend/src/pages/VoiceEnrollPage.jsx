import React from 'react';
import VoiceBiometricPage from './VoiceBiometricPage';

export default function VoiceEnrollPage({ selectedUser, onEnrollSuccess }) {
  return (
    <VoiceBiometricPage
      mode="enrollment"
      selectedUser={selectedUser}
      onEnrollSuccess={onEnrollSuccess}
    />
  );
}
