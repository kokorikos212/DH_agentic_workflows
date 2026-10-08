import React, { useState } from 'react';
import { Lock, User, Mail, ArrowRight, CheckCircle2, Shield, Eye, EyeOff, Sparkles } from 'lucide-react';
import { api } from '../api';

export interface LoggingPageProps {
  onLoginSuccess: (username: string) => void;
  defaultUsername?: string;
}

const DEMO_PASSWORD = 'demo1234';

export default function LoggingPage({ onLoginSuccess, defaultUsername = 'Panos' }: LoggingPageProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login');

  // Form State
  const [username, setUsername] = useState<string>(defaultUsername);
  const [email, setEmail] = useState<string>('analyst@talos-discourse.org');
  // The literal four-character value "****", not a display mask: the field is
  // type="password", so it renders as dots either way, and these characters
  // are what the form actually submits.
  const [password, setPassword] = useState<string>('****');
  const [confirmPassword, setConfirmPassword] = useState<string>('••••••••••••');
  const [showPassword, setShowPassword] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg('');

    if (!username.trim()) {
      setErrorMsg('Please provide a valid username.');
      return;
    }

    if (mode === 'register') {
      if (!email.trim() || !email.includes('@')) {
        setErrorMsg('Please enter a valid email address.');
        return;
      }
      if (password !== confirmPassword) {
        setErrorMsg('Passwords do not match.');
        return;
      }
    }

    setIsLoading(true);
    try {
      // Real authentication against the Digital_Humanities user enclave
      // (data/users/{uid}) via POST /api/auth
      const res = mode === 'login'
        ? await api.login(username.trim(), password)
        : await api.register(username.trim(), password);
      setIsLoading(false);
      if (!res.ok) {
        setErrorMsg(res.message || 'Authentication failed.');
        return;
      }
      onLoginSuccess(username.trim());
    } catch (err) {
      setIsLoading(false);
      setErrorMsg(`Backend unavailable: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleQuickDemo = async () => {
    setUsername('Panos');
    setPassword('****');
    setIsLoading(true);
    try {
      // Seamless demo access: signs in the demo user, seeding the sandbox
      // account on first use (register → login).
      let res = await api.login('Panos', DEMO_PASSWORD);
      if (!res.ok) {
        await api.register('Panos', DEMO_PASSWORD);
        res = await api.login('Panos', DEMO_PASSWORD);
      }
      setIsLoading(false);
      if (!res.ok) {
        setErrorMsg(res.message || 'Demo access failed.');
        return;
      }
      onLoginSuccess('Panos');
    } catch (err) {
      setIsLoading(false);
      setErrorMsg(`Backend unavailable: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div
      id="logging-page"
      className="min-h-screen w-full bg-slate-950 text-slate-100 flex flex-col items-center justify-center p-4 sm:p-6 select-none font-sans relative"
    >
      {/* Subtle radial ambient background */}
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,rgba(30,41,59,0.5)_0%,rgba(2,6,23,1)_80%)] pointer-events-none" />

      {/* Centered Minimal Logging / Entry Box */}
      <div className="relative z-10 w-full max-w-md bg-slate-900/90 border border-slate-800 rounded-2xl shadow-2xl p-6 sm:p-8 backdrop-blur-md">

        {/* Minimal Header Monogram */}
        <div className="text-center mb-6">
          <div className="inline-flex items-center justify-center w-12 h-12 rounded-xl bg-slate-800 border border-slate-700/80 shadow-md text-2xl mb-3">
            🏛️
          </div>
          <h1 className="text-xl font-bold tracking-tight text-white">Talos Studio</h1>
          <p className="text-xs text-slate-400 mt-1">Discourse Graph & In-Memory SPARQL Engine</p>
        </div>

        {/* Segmented Mode Switcher: Log In | Register */}
        <div className="grid grid-cols-2 p-1 bg-slate-950 rounded-xl border border-slate-800 mb-6">
          <button
            type="button"
            id="tab-login"
            onClick={() => {
              setMode('login');
              setErrorMsg('');
            }}
            className={`py-2 text-xs font-semibold rounded-lg transition-all cursor-pointer ${
              mode === 'login'
                ? 'bg-blue-600 text-white shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Log In
          </button>
          <button
            type="button"
            id="tab-register"
            onClick={() => {
              setMode('register');
              setErrorMsg('');
            }}
            className={`py-2 text-xs font-semibold rounded-lg transition-all cursor-pointer ${
              mode === 'register'
                ? 'bg-blue-600 text-white shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Register
          </button>
        </div>

        {/* Error Notification */}
        {errorMsg && (
          <div className="mb-4 px-3 py-2 rounded-lg bg-red-950/60 border border-red-800/80 text-red-300 text-xs flex items-center gap-2">
            <span className="w-1.5 h-1.5 rounded-full bg-red-400" />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* Form Fields */}
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Username
            </label>
            <div className="relative">
              <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-slate-500">
                <User className="w-4 h-4" />
              </div>
              <input
                id="input-username"
                type="text"
                required
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="e.g. Panos"
                className="w-full bg-slate-950 border border-slate-800 rounded-xl pl-9 pr-3 py-2 text-xs text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-blue-500 transition-colors font-mono"
              />
            </div>
          </div>

          {mode === 'register' && (
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                Email Address
              </label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-slate-500">
                  <Mail className="w-4 h-4" />
                </div>
                <input
                  id="input-email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="analyst@domain.org"
                  className="w-full bg-slate-950 border border-slate-800 rounded-xl pl-9 pr-3 py-2 text-xs text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-blue-500 transition-colors font-mono"
                />
              </div>
            </div>
          )}

          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-xs font-medium text-slate-300">
                Password
              </label>
              <button
                type="button"
                onClick={() => setShowPassword(prev => !prev)}
                className="text-[11px] text-slate-400 hover:text-slate-200 flex items-center gap-1 cursor-pointer"
              >
                {showPassword ? <EyeOff className="w-3 h-3" /> : <Eye className="w-3 h-3" />}
                <span>{showPassword ? 'Hide' : 'Show'}</span>
              </button>
            </div>
            <div className="relative">
              <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-slate-500">
                <Lock className="w-4 h-4" />
              </div>
              <input
                id="input-password"
                type={showPassword ? 'text' : 'password'}
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••••••"
                className="w-full bg-slate-950 border border-slate-800 rounded-xl pl-9 pr-3 py-2 text-xs text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-blue-500 transition-colors font-mono"
              />
            </div>
          </div>

          {mode === 'register' && (
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                Confirm Password
              </label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-slate-500">
                  <Lock className="w-4 h-4" />
                </div>
                <input
                  id="input-confirm-password"
                  type={showPassword ? 'text' : 'password'}
                  required
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="••••••••••••"
                  className="w-full bg-slate-950 border border-slate-800 rounded-xl pl-9 pr-3 py-2 text-xs text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-blue-500 transition-colors font-mono"
                />
              </div>
            </div>
          )}

          {/* Submit Action */}
          <button
            id="btn-auth-submit"
            type="submit"
            disabled={isLoading}
            className="w-full mt-2 bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold py-2.5 px-4 rounded-xl flex items-center justify-center gap-2 shadow-lg shadow-blue-600/25 transition-all cursor-pointer disabled:opacity-50"
          >
            {isLoading ? (
              <span>Authenticating...</span>
            ) : mode === 'login' ? (
              <>
                <span>Log In</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </>
            ) : (
              <>
                <span>Create Account & Log In</span>
                <CheckCircle2 className="w-3.5 h-3.5" />
              </>
            )}
          </button>
        </form>

        {/* Quick Demo Access / Bypass */}
        <div className="mt-5 pt-5 border-t border-slate-800/80 flex flex-col items-center gap-2">
          <button
            type="button"
            onClick={handleQuickDemo}
            className="text-[11px] font-mono text-slate-400 hover:text-blue-400 flex items-center gap-1.5 transition-colors cursor-pointer"
          >
            <Sparkles className="w-3 h-3 text-amber-400" />
            <span>Quick Demo: Log in as <strong>Panos</strong></span>
          </button>
        </div>

        {/* Footer Security Note */}
        <div className="mt-4 text-center">
          <span className="inline-flex items-center gap-1 text-[10px] font-mono text-slate-500">
            <Shield className="w-3 h-3 text-slate-500" />
            Secure Local Enclave Authentication
          </span>
        </div>
      </div>
    </div>
  );
}
