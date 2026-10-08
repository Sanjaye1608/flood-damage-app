import { Platform } from 'react-native';

// Set EXPO_PUBLIC_API_URL to the computer's LAN address when using a physical phone.
export const API_URL = (process.env.EXPO_PUBLIC_API_URL ||
    (Platform.OS === 'android' ? 'http://10.0.2.2:5000' : 'http://127.0.0.1:5000')).replace(/\/$/, '');

export async function getJson(path) {
    const response = await fetch(`${API_URL}${path}`);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || `Server returned ${response.status}`);
    return body;
}
