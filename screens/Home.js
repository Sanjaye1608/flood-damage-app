import React, { useEffect, useState } from 'react';
import {
  ActivityIndicator, Image, KeyboardAvoidingView, Platform, ScrollView,
  StyleSheet, Text, TextInput, TouchableOpacity, View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import * as ImagePicker from 'expo-image-picker';
import { API_URL } from './api';

const IMPACT = {
  'No damage': ['#54816e', '#eaf3ed'],
  Mild: ['#a87934', '#fbf2e2'],
  Severe: ['#b55d49', '#f9ece7'],
};

function ScoreCard({ result }) {
  const [tone, background] = IMPACT[result.predicted_class] || IMPACT.Mild;
  return (
    <View style={styles.resultCard}>
      <Text style={styles.resultEyebrow}>MULTIMODAL RESULT</Text>
      <View style={styles.resultTop}>
        <View style={{ flex: 1 }}>
          <Text style={styles.resultHeading}>Estimated flood severity</Text>
          <Text style={styles.resultSub}>Satellite image + selected post</Text>
        </View>
        <Text style={[styles.resultBadge, { color: tone, backgroundColor: background }]}>{result.predicted_class}</Text>
      </View>
      <View style={styles.confidenceRow}>
        <Text style={styles.confidenceLabel}>Model score</Text>
        <Text style={[styles.confidenceValue, { color: tone }]}>{Math.round((result.confidence || 0) * 100)}%</Text>
      </View>
      <View style={styles.track}><View style={[styles.fill, { width: `${Math.round((result.confidence || 0) * 100)}%`, backgroundColor: tone }]} /></View>
      <Text style={styles.scoreTitle}>Scores by severity</Text>
      {Object.entries(result.all_scores || {}).map(([label, score]) => {
        const [color] = IMPACT[label] || IMPACT.Mild;
        return <View key={label} style={styles.scoreRow}>
          <Text style={styles.scoreLabel}>{label}</Text><View style={styles.smallTrack}><View style={[styles.smallFill, { width: `${Math.round(score * 100)}%`, backgroundColor: color }]} /></View><Text style={styles.scoreValue}>{Math.round(score * 100)}%</Text>
        </View>;
      })}
      <Text style={styles.resultNotice}>{result.notice || 'Estimate only. Verify against the image date and local conditions.'}</Text>
    </View>
  );
}

export default function Home() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState('');
  const [image, setImage] = useState(null);
  const [query, setQuery] = useState('flood');
  const [posts, setPosts] = useState([]);
  const [tweetText, setTweetText] = useState('');
  const [tweetUrl, setTweetUrl] = useState('');
  const [searching, setSearching] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  useEffect(() => {
    fetch(`${API_URL}/health`).then((response) => response.json()).then(setHealth)
      .catch((e) => setHealthError(e.message || 'Flood severity API is not reachable.'));
  }, []);

  const chooseImage = async () => {
    setError('');
    try {
      const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
      if (!permission.granted) { setError('Allow access to photos to select the satellite image.'); return; }
      const picked = await ImagePicker.launchImageLibraryAsync({ mediaTypes: ['images'], quality: 1 });
      if (!picked.canceled && picked.assets?.[0]) { setImage(picked.assets[0]); setResult(null); }
    } catch (e) { setError(e.message || 'Could not open the image library.'); }
  };

  const searchX = async () => {
    if (!query.trim()) { setError('Enter a keyword to search the local dataset.'); return; }
    setSearching(true); setError(''); setPosts([]);
    try {
      const response = await fetch(`${API_URL}/tweets/search`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: query.trim() }),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.error || `Dataset search returned ${response.status}`);
      setPosts(body.posts || []);
      if (!body.posts?.length) setError('No saved posts matched. Try a broader keyword such as flood, hurricane, or damage.');
    } catch (e) { setError(e.message); }
    finally { setSearching(false); }
  };

  const selectPost = (post) => { setTweetText(post.text); setTweetUrl(post.url); setResult(null); };

  const analyze = async () => {
    if (!image) { setError('Choose a satellite image first.'); return; }
    if (!tweetText.trim()) { setError('Search for or paste a flood-related X post first.'); return; }
    setAnalyzing(true); setError(''); setResult(null);
    try {
      const form = new FormData();
      const filename = image.fileName || image.uri.split('/').pop() || 'satellite-image.jpg';
      const extension = filename.split('.').pop()?.toLowerCase();
      const mime = extension === 'png' ? 'image/png' : extension === 'webp' ? 'image/webp' : extension === 'tif' || extension === 'tiff' ? 'image/tiff' : 'image/jpeg';
      form.append('image', { uri: image.uri, name: filename, type: mime });
      form.append('tweet_text', tweetText.trim());
      if (tweetUrl) form.append('tweet_url', tweetUrl);
      const response = await fetch(`${API_URL}/predict`, { method: 'POST', body: form });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.error || `Analysis returned ${response.status}`);
      setResult(body);
    } catch (e) { setError(`${e.message} Check the API and model setup.`); }
    finally { setAnalyzing(false); }
  };

  return (
    <KeyboardAvoidingView style={styles.page} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
      <ScrollView contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled" showsVerticalScrollIndicator={false}>
        <View style={styles.header}>
          <View style={styles.logo}><Ionicons name="water" size={19} color="#fff" /></View>
          <View style={{ flex: 1 }}><Text style={styles.brand}>FloodWatch</Text><Text style={styles.brandSub}>SATELLITE + SOCIAL SIGNALS</Text></View>
          <View style={styles.live}><View style={[styles.liveDot, !health && styles.liveDotOff]} /><Text style={styles.liveText}>{health ? 'API online' : 'Connecting'}</Text></View>
        </View>

        <Text style={styles.kicker}>MULTIMODAL FLOOD SEVERITY</Text>
        <Text style={styles.title}>Satellite image + X post</Text>
        <Text style={styles.subtitle}>Combine an uploaded image with a labeled disaster post for one severity estimate.</Text>

        {healthError ? <Text style={styles.connectionError}>{healthError} Start the server with python backend_flask.py.</Text> : null}

        <View style={styles.sectionHead}><View style={styles.step}><Text style={styles.stepText}>01</Text></View><View style={{ flex: 1 }}><Text style={styles.sectionTitle}>Satellite image</Text><Text style={styles.sectionSub}>Choose the image you want to assess</Text></View></View>
        <TouchableOpacity style={[styles.upload, image && styles.uploadSelected]} onPress={chooseImage} accessibilityRole="button">
          {image ? <>
            <Image source={{ uri: image.uri }} style={styles.preview} />
            <View style={styles.imageCaption}><Ionicons name="checkmark-circle" size={16} color="#4d8066" /><Text style={styles.imageName} numberOfLines={1}>{image.fileName || image.uri.split('/').pop() || 'Selected image'}</Text><TouchableOpacity onPress={() => { setImage(null); setResult(null); }}><Ionicons name="close-circle" size={20} color="#818e86" /></TouchableOpacity></View>
          </> : <View style={styles.uploadEmpty}>
            <View style={styles.uploadIcon}><Ionicons name="cloud-upload-outline" size={25} color="#527866" /></View>
            <Text style={styles.uploadTitle}>Choose satellite image</Text>
            <Text style={styles.uploadHint}>JPG, PNG, WebP or TIFF · up to 16 MB</Text>
            <View style={styles.browse}><Text style={styles.browseText}>Browse images</Text></View>
          </View>}
        </TouchableOpacity>

        <View style={[styles.sectionHead, { marginTop: 25 }]}><View style={styles.step}><Text style={styles.stepText}>02</Text></View><View style={{ flex: 1 }}><Text style={styles.sectionTitle}>Flood-related X post</Text><Text style={styles.sectionSub}>Search the local dataset or paste a post</Text></View></View>
        <View style={styles.searchCard}>
          <Text style={styles.fieldLabel}>SEARCH LABELED DATASET POSTS</Text>
          <View style={styles.searchRow}>
            <Ionicons name="search-outline" size={17} color="#89978e" />
            <TextInput style={styles.searchInput} value={query} onChangeText={setQuery} placeholder="Try flood, hurricane, damage…" placeholderTextColor="#9aa49e" returnKeyType="search" onSubmitEditing={searchX} />
            <TouchableOpacity style={[styles.searchButton, searching && { opacity: 0.7 }]} onPress={searchX} disabled={searching}>
              {searching ? <ActivityIndicator size="small" color="#fff" /> : <Text style={styles.searchButtonText}>Search dataset</Text>}
            </TouchableOpacity>
          </View>
          <Text style={styles.searchHint}>Searches the 900 locally stored labeled posts. No Bearer Token or live X request needed.</Text>
        </View>

        {posts.length > 0 ? <View style={styles.postList}>
          <Text style={styles.fieldLabel}>{posts.length} RECENT POSTS · SELECT ONE</Text>
          {posts.map((post) => <TouchableOpacity key={post.id} style={[styles.postCard, tweetUrl === post.url && styles.postSelected]} onPress={() => selectPost(post)}>
            <View style={styles.postMeta}><Text style={styles.postAuthor}>{post.author}{post.username ? ` · @${post.username}` : ''}</Text><Text style={styles.postTime}>{post.created_at ? new Date(post.created_at).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' }) : ''}</Text></View>
            <Text style={styles.postText} numberOfLines={4}>{post.text}</Text>
            <View style={styles.postFoot}><Text style={styles.postStats}>{post.source || 'Dataset post'}</Text><Text style={styles.selectText}>{tweetUrl === post.url ? 'Selected ✓' : 'Use this post'}</Text></View>
          </TouchableOpacity>)}
        </View> : null}

        <View style={styles.manualWrap}>
          <Text style={styles.fieldLabel}>SELECTED / PASTED POST TEXT</Text>
          <TextInput style={styles.tweetInput} value={tweetText} onChangeText={(value) => { setTweetText(value); setResult(null); }} placeholder="Select a post above, or paste the text of a flood-related X post…" placeholderTextColor="#9aa49e" multiline maxLength={4000} textAlignVertical="top" />
          {tweetUrl ? <Text style={styles.sourceLink}>Source: {tweetUrl}</Text> : <Text style={styles.searchHint}>Pasted post text works without live X search credentials.</Text>}
        </View>

        <TouchableOpacity style={[styles.analyzeButton, analyzing && styles.buttonBusy]} onPress={analyze} disabled={analyzing}>
          {analyzing ? <ActivityIndicator color="#fff" /> : <><Ionicons name="analytics-outline" size={19} color="#fff" /><Text style={styles.analyzeText}>Estimate flood severity</Text><Ionicons name="arrow-forward" size={17} color="#dce8df" /></>}
        </TouchableOpacity>
        {error ? <View style={styles.errorBox}><Ionicons name="alert-circle-outline" size={18} color="#a34f3d" /><Text style={styles.errorText}>{error}</Text></View> : null}
        {result ? <ScoreCard result={result} /> : null}
        <Text style={styles.disclaimer}>The model output is an estimate, not an emergency alert. Confirm satellite acquisition date, location, and local conditions.</Text>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  page: { flex: 1, backgroundColor: '#f5f7f3' }, content: { paddingHorizontal: 21, paddingTop: Platform.OS === 'ios' ? 61 : 28, paddingBottom: 42 },
  header: { flexDirection: 'row', alignItems: 'center', gap: 10, marginBottom: 29 }, logo: { width: 38, height: 38, borderRadius: 13, backgroundColor: '#557b68', alignItems: 'center', justifyContent: 'center' },
  brand: { fontSize: 16, fontWeight: '800', color: '#2b4035' }, brandSub: { marginTop: 2, color: '#85938a', fontSize: 8, fontWeight: '800', letterSpacing: 1 },
  live: { flexDirection: 'row', alignItems: 'center', gap: 6, paddingHorizontal: 9, paddingVertical: 7, borderRadius: 12, backgroundColor: '#eaf0eb' }, liveDot: { width: 7, height: 7, borderRadius: 4, backgroundColor: '#4c8a67' }, liveDotOff: { backgroundColor: '#bd8950' }, liveText: { color: '#63766a', fontSize: 9, fontWeight: '700' },
  kicker: { color: '#72887a', fontSize: 9, letterSpacing: 1.6, fontWeight: '800' }, title: { marginTop: 6, fontSize: 27, lineHeight: 33, color: '#293d32', fontWeight: '800', letterSpacing: -0.5 }, subtitle: { marginTop: 5, color: '#7f8c84', fontSize: 12, lineHeight: 19 },
  connectionError: { color: '#9c4e3e', fontSize: 10, marginTop: 8 },
  sectionHead: { flexDirection: 'row', alignItems: 'center', gap: 10, marginTop: 23, marginBottom: 11 }, step: { width: 29, height: 29, borderRadius: 10, backgroundColor: '#e6eee7', alignItems: 'center', justifyContent: 'center' }, stepText: { color: '#527361', fontSize: 10, fontWeight: '800' }, sectionTitle: { color: '#34483c', fontSize: 14, fontWeight: '800' }, sectionSub: { marginTop: 2, color: '#87948c', fontSize: 10 },
  upload: { borderWidth: 1, borderColor: '#dce5dd', borderStyle: 'dashed', borderRadius: 16, overflow: 'hidden', backgroundColor: '#fff' }, uploadSelected: { borderStyle: 'solid' }, uploadEmpty: { alignItems: 'center', paddingVertical: 19, paddingHorizontal: 14 }, uploadIcon: { width: 43, height: 43, borderRadius: 15, backgroundColor: '#eaf1eb', alignItems: 'center', justifyContent: 'center' }, uploadTitle: { marginTop: 9, color: '#3c5346', fontSize: 12, fontWeight: '800' }, uploadHint: { marginTop: 5, color: '#98a39b', fontSize: 9 }, browse: { marginTop: 11, borderRadius: 10, backgroundColor: '#edf3ee', paddingHorizontal: 13, paddingVertical: 7 }, browseText: { color: '#527563', fontSize: 9, fontWeight: '800' }, preview: { height: 195, width: '100%', backgroundColor: '#e9efea' }, imageCaption: { flexDirection: 'row', alignItems: 'center', gap: 7, padding: 10 }, imageName: { flex: 1, color: '#586d60', fontSize: 10, fontWeight: '700' },
  searchCard: { borderRadius: 14, borderWidth: 1, borderColor: '#e3e9e3', padding: 12, backgroundColor: '#fff' }, fieldLabel: { color: '#829087', fontSize: 8, letterSpacing: 1, fontWeight: '800' }, searchRow: { flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 9 }, searchInput: { flex: 1, minWidth: 40, color: '#34483c', fontSize: 11, paddingVertical: 7 }, searchButton: { paddingHorizontal: 12, height: 33, borderRadius: 10, backgroundColor: '#557866', alignItems: 'center', justifyContent: 'center' }, searchButtonText: { color: '#fff', fontWeight: '800', fontSize: 9 }, searchHint: { marginTop: 6, color: '#96a098', fontSize: 9, lineHeight: 14 },
  postList: { marginTop: 13, gap: 8 }, postCard: { borderWidth: 1, borderColor: '#e4e9e4', borderRadius: 13, padding: 11, backgroundColor: '#fff' }, postSelected: { borderColor: '#679078', backgroundColor: '#f3f8f3' }, postMeta: { flexDirection: 'row', justifyContent: 'space-between', gap: 7 }, postAuthor: { color: '#63796a', fontSize: 9, fontWeight: '800', flex: 1 }, postTime: { color: '#99a39c', fontSize: 8 }, postText: { color: '#3e4e43', fontSize: 11, lineHeight: 17, marginTop: 7 }, postFoot: { flexDirection: 'row', justifyContent: 'space-between', marginTop: 8 }, postStats: { color: '#95a098', fontSize: 9 }, selectText: { color: '#537b65', fontSize: 9, fontWeight: '800' },
  manualWrap: { marginTop: 15, borderRadius: 14, borderWidth: 1, borderColor: '#e3e9e3', padding: 12, backgroundColor: '#fff' }, tweetInput: { minHeight: 96, marginTop: 7, padding: 0, color: '#3b4d41', fontSize: 11, lineHeight: 17 }, sourceLink: { marginTop: 6, color: '#738c7a', fontSize: 9 },
  analyzeButton: { marginTop: 17, height: 49, borderRadius: 15, backgroundColor: '#405f4e', flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 9 }, buttonBusy: { opacity: 0.7 }, analyzeText: { color: '#fff', fontSize: 12, fontWeight: '800' },
  errorBox: { flexDirection: 'row', alignItems: 'flex-start', gap: 8, marginTop: 11, padding: 11, borderRadius: 12, backgroundColor: '#f8ebe6' }, errorText: { flex: 1, color: '#944d3d', fontSize: 10, lineHeight: 15 },
  resultCard: { marginTop: 16, backgroundColor: '#fff', borderWidth: 1, borderColor: '#e2e9e2', borderRadius: 16, padding: 15 }, resultEyebrow: { color: '#7e9084', fontSize: 8, letterSpacing: 1, fontWeight: '800' }, resultTop: { flexDirection: 'row', alignItems: 'center', gap: 7, marginTop: 7 }, resultHeading: { color: '#35493d', fontSize: 14, fontWeight: '800' }, resultSub: { color: '#8a968e', fontSize: 9, marginTop: 3 }, resultBadge: { overflow: 'hidden', borderRadius: 10, paddingHorizontal: 10, paddingVertical: 6, fontSize: 10, fontWeight: '800' }, confidenceRow: { flexDirection: 'row', justifyContent: 'space-between', marginTop: 16 }, confidenceLabel: { color: '#738178', fontSize: 10 }, confidenceValue: { fontSize: 10, fontWeight: '800' }, track: { height: 7, backgroundColor: '#edf0ec', borderRadius: 5, marginTop: 6, overflow: 'hidden' }, fill: { height: '100%', borderRadius: 5 }, scoreTitle: { color: '#56685d', fontSize: 10, fontWeight: '800', marginTop: 15, marginBottom: 8 }, scoreRow: { flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 7 }, scoreLabel: { width: 82, color: '#7c8981', fontSize: 9 }, smallTrack: { flex: 1, height: 5, borderRadius: 4, backgroundColor: '#eff1ee', overflow: 'hidden' }, smallFill: { height: '100%', borderRadius: 4 }, scoreValue: { width: 30, textAlign: 'right', color: '#6d7b72', fontSize: 9 }, resultNotice: { marginTop: 12, color: '#8b9690', fontSize: 9, lineHeight: 14 },
  disclaimer: { marginTop: 15, color: '#8c9991', fontSize: 9, lineHeight: 14, textAlign: 'center' },
});
